"""The policy/value network of PUCT (`net` section, algorithm `puct`, generator `graph`).

It reads an UNFINISHED molecule (every state of the graph generator is a molecule: STOP only fills the free valences with
hydrogen) as a graph, with the focus atom marked, and gives two things:

  policy  a logit CORRECTION for every legal move, added to the generator's own prior:  p = softmax(hw x log prior + correction).
          The correction comes from the state's embedding and an embedding of the move's keys (signature, coarse and full focus
          context: the keys of the GNRPA tables, hashed), is bounded by `logit_clip` (tanh) and starts at 0, so an untrained
          network IS the prior.
  value   the reward the search finds below the state (a sigmoid in [0, 1], like the `product` reward): head 0 = the whole
          product; with `heads: per_target` one more head per product component, so the distinct signals are kept apart.

It is trained on samples the searches record (`puct.record_nodes`): per node the policy target (visit counts of the children)
and the value targets (the best reward found below the node, and the mean). Samples are plain numpy dictionaries stored in
`<net_dir>/samples/r<round>.joblib`; versions of the network in `ModelStore(<net_dir>)` like the other models. The encoder is the
AttentiveFP of the surrogate (learning/neural.py); torch and torch_geometric are needed (`pip install -e .[neural]`).
"""

import copy
import glob
import hashlib
import logging
import math
import os
import random
import time
import warnings
import zlib

import numpy as np
import torch
from torch import nn

from graphgame.model import element_of
from learning.neural import resolve_device

logger = logging.getLogger(__name__)

ELEMENTS = ("C", "N", "O", "S", "F", "Cl")
N_NODE = 24                      # element (6 + other), charge (4), aromatic, degree (6), grown / focus / frontier, in a ring, can take a substituent, empty
N_EDGE = 4                       # bond: single, double, triple, aromatic
N_GLOBAL = 5                     # size, weight bound, rings, moves played, focus position
KEYS = 3                         # move keys used: signature, coarse context, full context
_CHARGE = {-1: 0, 0: 1, 1: 2}


# --------------------------------------------------------------------------------------------------- features
def featurize(state):
    """(x, edge_index, edge_attr, glob) numpy arrays of a graph-generator state."""
    n = len(state.el)
    x = np.zeros((max(n, 1), N_NODE), dtype=np.float32)
    if n == 0:
        x[0, 23] = 1.0                                         # the empty start state: one blank atom
    in_ring = set().union(*state.rings) if state.rings else set()
    for i in range(n):
        element = element_of(state.el[i])
        x[i, ELEMENTS.index(element) if element in ELEMENTS else len(ELEMENTS)] = 1.0
        x[i, 7 + _CHARGE.get(state.charge[i], 3)] = 1.0
        x[i, 11] = float(state.el[i].islower())
        x[i, 12 + min(len(state.nbrs[i]), 5)] = 1.0
        x[i, 18 + (0 if i < state.focus else 1 if i == state.focus else 2)] = 1.0
        x[i, 21] = float(i in in_ring)
        x[i, 22] = float(state.sub[i])
    edges, attrs = [], []
    for i, neighbours in enumerate(state.nbrs):
        for j, order in neighbours:
            edges.append((i, j))
            row = [0.0] * N_EDGE
            row[min(max(order, 1), 4) - 1] = 1.0
            attrs.append(row)
    edge_index = np.array(edges, dtype=np.int64).T.reshape(2, -1)
    edge_attr = np.array(attrs, dtype=np.float32).reshape(-1, N_EDGE)
    top = float(state.CFG.max_mol_weight)
    glob = np.array([n / 40.0, state.lb / top, len(state.rings) / 6.0, len(state.seq) / 60.0, state.focus / max(n, 1)], dtype=np.float32)
    return x, edge_index, edge_attr, glob


VALUE_SOURCE = {"best": "v_best", "mean": "v_mean", "outcome": "v_out"}   # net.value_target -> the sample field
_key_ids = {}


def move_ids(codes, buckets):
    """(moves, KEYS) int array: the first KEYS table keys of every move (`state.policy_codes`), hashed into `buckets` (crc32 of the
    repr: the same in every process, unlike `hash`)."""
    out = np.zeros((len(codes), KEYS), dtype=np.int64)
    for m, code in enumerate(codes):
        for k in range(KEYS):
            key = (k, code[k], buckets)
            if key not in _key_ids:
                _key_ids[key] = zlib.crc32(repr((k, code[k])).encode()) % buckets
            out[m, k] = _key_ids[key]
    return out


def make_sample(state, codes, beta, target, v_best, v_mean, visits, search, buckets, v_out=None, final=None):
    """One training sample of a recorded node (numpy only, so it pickles small and crosses processes). `v_out` = the outcome
    vector of the episode the node belongs to (`puct.play: episode`; else the best vector below the node). `final` (canonical SMILES
    of the episode's final molecule, `net.outcome: oracle`): the outcome is NOT known yet, the campaign attaches the oracle label of
    that molecule at training time (`attach_outcomes`); a FINISHED state recorded with no moves (`codes=[]`, visits 0) teaches the
    value heads only."""
    x, edge_index, edge_attr, glob = featurize(state)
    sample = {"x": x, "edge_index": edge_index.astype(np.int32), "edge_attr": edge_attr, "glob": glob,
            "ids": move_ids(codes, buckets).astype(np.int32), "beta": np.asarray(beta, dtype=np.float32),
            "target": np.asarray(target, dtype=np.float32), "v_best": np.asarray(v_best, dtype=np.float32),
            "v_mean": np.asarray(v_mean, dtype=np.float32), "v_out": np.asarray(v_best if v_out is None else v_out, dtype=np.float32),
            "visits": int(visits), "search": search}
    if final is not None:
        sample["final"] = final
    return sample


def terminal_sample(state, final, search, heads, buckets):
    """The finished state of an episode as a sample with no move to choose (value heads only; outcome attached later)."""
    nan = np.full(heads, np.nan)
    return make_sample(state, [], [], [], nan, nan, 0, search, buckets, v_out=nan, final=final)


# ----------------------------------------------------------------------------------------------------- network
class PolicyValueNet(nn.Module):
    def __init__(self, arch):
        super().__init__()
        from torch_geometric.nn.models import AttentiveFP

        self.arch = arch
        hidden, heads = arch["hidden_channels"], arch["head_hidden"]
        self.encoder = AttentiveFP(in_channels=N_NODE, hidden_channels=hidden, out_channels=hidden, edge_dim=N_EDGE,
                                   num_layers=arch["num_layers"], num_timesteps=arch["num_timesteps"], dropout=arch["dropout"])
        self.glob = nn.Linear(N_GLOBAL, hidden)
        self.moves = nn.ModuleList([nn.Embedding(arch["hash_buckets"], arch["move_dim"]) for _ in range(KEYS)])
        self.policy = nn.Sequential(nn.Linear(hidden + arch["move_dim"], heads), nn.ReLU(), nn.Linear(heads, 1))
        self.value = nn.Sequential(nn.Linear(hidden, heads), nn.ReLU(), nn.Linear(heads, arch["n_heads"]))
        nn.init.zeros_(self.policy[2].weight)                  # the correction starts at 0: the network starts as the prior
        nn.init.zeros_(self.policy[2].bias)

    def forward(self, x, edge_index, edge_attr, batch, glob, move_state, ids):
        """(correction per move, value per state): the correction is clip x tanh(raw / clip); the value is a sigmoid."""
        h = torch.relu(self.encoder(x, edge_index, edge_attr, batch) + self.glob(glob))
        m = sum(self.moves[k](ids[:, k]) for k in range(KEYS))
        raw = self.policy(torch.cat([h[move_state], m], dim=1)).squeeze(-1)
        clip = self.arch["logit_clip"]
        return clip * torch.tanh(raw / clip), torch.sigmoid(self.value(h))


def collate(samples, device):
    """Tensors of a list of samples (as `make_sample` gives them)."""
    xs, eis, eas, globs, ids, beta, target, move_state, batch = [], [], [], [], [], [], [], [], []
    offset = 0
    for g, s in enumerate(samples):
        n = s["x"].shape[0]
        xs.append(s["x"])
        eis.append(s["edge_index"].astype(np.int64) + offset)
        eas.append(s["edge_attr"])
        globs.append(s["glob"])
        ids.append(s["ids"].astype(np.int64))
        beta.append(s["beta"])
        if "target" in s:
            target.append(s["target"])
        move_state.append(np.full(len(s["beta"]), g, dtype=np.int64))
        batch.append(np.full(n, g, dtype=np.int64))
        offset += n

    def tensor(parts, dtype, axis=0):
        return torch.from_numpy(np.concatenate(parts, axis=axis)).to(dtype).to(device)

    out = {"x": tensor(xs, torch.float32), "edge_index": tensor(eis, torch.long, axis=1), "edge_attr": tensor(eas, torch.float32),
           "batch": tensor(batch, torch.long), "glob": torch.from_numpy(np.stack(globs)).to(device),
           "move_state": tensor(move_state, torch.long), "ids": tensor(ids, torch.long), "beta": tensor(beta, torch.float32)}
    if target:
        out["target"] = tensor(target, torch.float32)
    return out


def _forward(net, b):
    return net(b["x"], b["edge_index"], b["edge_attr"], b["batch"], b["glob"], b["move_state"], b["ids"])


# ------------------------------------------------------------------------------------------------------ model
class PolicyValueModel:
    """A trained network + what the searches need to run it: picklable (CPU weights, the torch module is rebuilt on first use)."""

    def __init__(self, arch, head_names):
        self.arch = dict(arch, n_heads=len(head_names))
        self.head_names = list(head_names)
        self.state = None                                      # CPU state_dict
        self.trained = True                                    # False for `initial_model`: random weights, no value information yet
        self.scale = 1.0                                       # factor on the policy correction (`policy_net` sets it to meet a KL budget)
        self.predict_device, self.predict_threads = "cpu", 1
        self._nets = {}

    def set_runtime(self, settings):
        runtime = (settings.predict_device, settings.predict_threads)
        if runtime != (self.predict_device, self.predict_threads):
            self.predict_device, self.predict_threads = runtime
            self._nets = {}

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_nets"] = {}
        return state

    def build(self):
        return PolicyValueNet(self.arch)

    def _net(self, device):
        if device not in self._nets:
            net = self.build()
            net.load_state_dict(self.state)
            self._nets[device] = net.to(device).eval()
        return self._nets[device]

    def infer(self, states, ids, chunk=128):
        """(corrections, values) for `states`: a list of numpy arrays (one per state, one entry per legal move: `ids[i]` = the move
        keys from `move_ids`) and an (n, heads) array of values. `corrections` are all 0 for a model that was never trained."""
        device = "cuda" if self.predict_device == "cuda" and torch.cuda.is_available() else "cpu"
        net = self._net(device)
        corrections, values = [], []
        old = torch.get_num_threads()
        if device == "cpu":
            torch.set_num_threads(self.predict_threads)
        try:
            with torch.no_grad():
                for k in range(0, len(states), chunk):
                    part = [dict(zip(("x", "edge_index", "edge_attr", "glob"), featurize(s)), ids=i, beta=np.zeros(len(i), dtype=np.float32))
                            for s, i in zip(states[k:k + chunk], ids[k:k + chunk])]
                    b = collate(part, device)
                    corr, value = _forward(net, b)
                    corr, value = corr.cpu().numpy() * getattr(self, "scale", 1.0), value.cpu().numpy()
                    cuts = np.cumsum([len(p["beta"]) for p in part])[:-1]
                    corrections += [c.astype(np.float64) for c in np.split(corr, cuts)]
                    values.append(value.astype(np.float64))
        finally:
            torch.set_num_threads(old)
        return corrections, (np.concatenate(values) if values else np.zeros((0, len(self.head_names))))


# --------------------------------------------------------------------------------------------------- samples
def _samples_dir(directory):
    return os.path.join(directory, "samples")


def save_samples(directory, round_number, samples):
    import joblib

    os.makedirs(_samples_dir(directory), exist_ok=True)
    path = os.path.join(_samples_dir(directory), f"r{round_number:04d}.joblib")
    joblib.dump([dict(s, round=round_number) for s in samples], path + ".tmp", compress=3)
    os.replace(path + ".tmp", path)
    return path


def load_samples(directory, window=0, rounds=0):
    """The recorded samples, oldest round first; with `window` > 0 only the newest `window` (whole rounds are read newest first),
    with `rounds` > 0 only those of the newest `rounds` rounds (counted from the newest file: round r, r-1 ... r-rounds+1)."""
    import joblib

    files = sorted(glob.glob(os.path.join(_samples_dir(directory), "r*.joblib")))
    if rounds and files:
        newest = int(os.path.basename(files[-1])[1:-7])
        files = [f for f in files if int(os.path.basename(f)[1:-7]) > newest - rounds]
    kept, count = [], 0
    for path in reversed(files):
        part = joblib.load(path)
        kept.append(part)
        count += len(part)
        if window and count >= window:
            break
    samples = [s for part in reversed(kept) for s in part]
    return samples[-window:] if window else samples


def attach_outcomes(config, samples, buffer):
    """`net.outcome: oracle`: set `v_out` of every sample that names its `final` molecule to the oracle outcome vector
    [product, factors] of that molecule's buffer row (`rewards.outcome_vectors`); NaN where it has no label (the value loss skips
    those, their policy target still trains). Returns how many distinct final molecules are labelled / not."""
    from learning.rewards import outcome_vectors

    finals = sorted({s["final"] for s in samples if "final" in s})
    vectors = outcome_vectors(config.outcome_components(), config.product.floor, [buffer.row(f) for f in finals])
    found = dict(zip(finals, vectors))
    for s in samples:
        if "final" in s:
            s["v_out"] = found[s["final"]].astype(np.float32)
    labelled = int(np.isfinite(vectors[:, 0]).sum()) if len(finals) else 0
    return {"finals": len(finals), "labelled": labelled}


def reference_outcome_means(config, buffer):
    """Mean outcome vector [product, factors] of the buffer's labelled round-0 playouts (`rewards.outcome_vectors`), or None
    without any: the level the untrained network's value heads start at (`initial_model(config, value_mean=...)`)."""
    from learning.rewards import outcome_vectors

    rows = [row for row in buffer.rows() if row["round"] == 0]
    if not rows:
        return None
    vectors = outcome_vectors(config.outcome_components(), config.product.floor, rows)
    vectors = vectors[np.isfinite(vectors).all(axis=1)]
    return vectors.mean(axis=0) if len(vectors) else None


# ------------------------------------------------------------------------------------------------- pre-training
def _replayed_playouts(buffer):
    """[(canonical smiles, [(state, legal moves) at every position with a choice], final state)] of the buffer's labelled round-0
    playouts whose recorded moves the generator replays."""
    from graphgame.state import Move
    from search.base import new_state
    from search.policy import decode_sequence

    played = []
    for row in buffer.rows():
        encoded = row["meta"].get("sequence") if row["source"].startswith("round0:") else None
        if not encoded:
            continue
        state, positions = new_state(), []
        try:
            for move in decode_sequence(encoded, Move):
                legal = state.legal_moves()
                if move not in legal:
                    raise ValueError("the generator does not accept the recorded move")
                if len(legal) > 1:
                    positions.append((state.clone(), legal))
                state.play(move)
        except Exception:
            continue
        if state.terminal():
            played.append((row["smiles"], positions, state))
    return played


def pretrain_samples(config, buffer, scorer, rng=None):
    """Round 0's bootstrap of the network (`net.outcome: leaf`), from the labelled random playouts of the prior (their move sequences
    are in the buffer rows). Every playout is replayed; `pretrain_nodes` of its positions with a choice become samples whose value
    target is the reward vector of the playout's final molecule under `scorer` (the leaf evaluator, a `product`, already trained on
    the round-0 labels): the value of a position under the prior's own play. The policy target is the prior itself (the playouts
    ARE prior samples, so there is nothing else to imitate; it keeps the correction at 0)."""
    rng = rng or random.Random(config.seed)
    hw = config.heuristic_weight
    played = _replayed_playouts(buffer)
    if not played:
        return []
    factors = scorer.factors_many([final for _, _, final in played])
    samples = []
    for (smiles, positions, _), row in zip(played, factors):
        reward = scorer.combine(row)
        if scorer.is_failure(reward):
            continue
        outcome = np.concatenate([[reward], row])
        if len(positions) > config.net.pretrain_nodes:
            positions = [positions[i] for i in sorted(rng.sample(range(len(positions)), config.net.pretrain_nodes))]
        for state, legal in positions:
            beta = np.array([hw * x for x in state.move_log_priors()], dtype=np.float64) if hw else np.zeros(len(legal))
            prior = np.exp(beta - beta.max())
            samples.append(make_sample(state, state.policy_codes(legal), beta, prior / prior.sum(), outcome, outcome, 1,
                                       "pre:" + smiles, config.net.hash_buckets, v_out=outcome))
    return samples


def _logit(mean):
    mean = np.clip(np.asarray(mean, dtype=np.float64), 1e-3, 1 - 1e-3)
    return np.log(mean / (1 - mean))


def initial_model(config, value_mean=None):
    """The untrained network of the one-network version (`net.outcome: oracle`): random weights except the last layer of the policy
    head (a correction of 0: the prior) and of the value heads (every head says 0.5), flagged `trained = False`. The searches use it
    like any other version (policy = the prior, every value 0.5); only the first training differs: it starts from the mean of the
    targets (the value biases) instead of from these weights, which a few dozen optimizer steps could hardly move.
    `value_mean` (one entry per head, NaN = 0.5): the mean outcomes of the round-0 reference playouts; the value heads then start at
    these levels instead of 0.5, which would beat every finished molecule and make the first searches build huge molecules."""
    model = PolicyValueModel(architecture(config), head_names(config))
    net = model.build()
    nn.init.zeros_(net.value[2].weight)
    nn.init.zeros_(net.value[2].bias)
    if value_mean is not None:
        with torch.no_grad():
            net.value[2].bias.copy_(torch.from_numpy(_logit(np.nan_to_num(np.asarray(value_mean, dtype=np.float64), nan=0.5))).float())
    model.state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    model.trained = False
    return model


# ---------------------------------------------------------------------------------------------------- training
def is_validation_search(search, fraction):
    """True for a stable `fraction` of the searches (all the nodes of one tree go the same way: they are relatives)."""
    return int(hashlib.sha1(("net:" + str(search)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def head_names(config):
    """['product'] or ['product', <component scorer names>...] (`net.heads`)."""
    names = ["product"]
    if config.net.heads == "per_target":
        names += [f"{i}:{c['scorer']}" for i, c in enumerate(config.product.components)]
    return names


def architecture(config):
    n = config.net
    return {"hidden_channels": n.hidden_channels, "num_layers": n.num_layers, "num_timesteps": n.num_timesteps, "dropout": n.dropout,
            "move_dim": n.move_dim, "hash_buckets": n.hash_buckets, "head_hidden": n.head_hidden, "logit_clip": n.logit_clip}


def _value_targets(samples, source, heads):
    """(n, heads) array of the value targets (`source` = 'v_best' | 'v_mean'), NaN where a sample has no such head."""
    out = np.full((len(samples), heads), np.nan, dtype=np.float32)
    for i, s in enumerate(samples):
        v = s.get(source, s["v_best"])[:heads]
        out[i, :len(v)] = v
    return out


def _losses(net, b, value):
    """Per-sample (policy cross-entropy, value squared error averaged over the heads that have a target) of a collated batch."""
    from torch_geometric.utils import softmax

    corr, predicted = _forward(net, b)
    count = int(value.shape[0])
    p = softmax(b["beta"] + corr, b["move_state"], num_nodes=count)
    ce = torch.zeros(count, device=corr.device).index_add_(0, b["move_state"], -b["target"] * torch.log(p.clamp_min(1e-12)))
    ok = ~torch.isnan(value)
    squared = torch.where(ok, (predicted - torch.nan_to_num(value)) ** 2, torch.zeros_like(predicted))
    return ce, squared.sum(1) / ok.sum(1).clamp_min(1)


def _prior_ce(b, count):
    from torch_geometric.utils import softmax

    p = softmax(b["beta"], b["move_state"], num_nodes=count)
    return torch.zeros(count, device=b["beta"].device).index_add_(0, b["move_state"], -b["target"] * torch.log(p.clamp_min(1e-12)))


def _draw_weights(samples, indices):
    """Sampling weight of every training sample: 1 / the number of training samples that share its final molecule, so every oracle
    outcome gets the same share of the draws however many positions carry it (None when all weights are equal: a permutation is then
    used, as before)."""
    shared = {}
    for i in indices:
        key = samples[i].get("final")
        if key is not None:
            shared[key] = shared.get(key, 0) + 1
    w = np.array([1.0 / shared.get(samples[i].get("final"), 1) for i in indices], dtype=np.float64)
    return None if np.allclose(w, w[0]) else w


def train(config, samples, previous=None):
    """Fit a network on `samples`; returns (PolicyValueModel, meta) or (None, {"reason": ...}) when there are too few samples.
    `previous` (a PolicyValueModel) with the same architecture is trained on from its weights when `net.warm_start`.

    An epoch draws `net.epoch_fraction` of the training samples: a permutation when they all count alike, else (samples that share a
    final molecule, `net.outcome: oracle`) draws with replacement, every outcome with the same share (`_draw_weights`). The exposure of
    one outcome is then `window_rounds x epochs x epoch_fraction x` (its samples, at most `puct.record_nodes` + 1): `meta["exposure"]`
    = draws per training sample, `meta["outcome_exposure"]` = draws per distinct final molecule (mean, and the range over outcomes).
    The policy loss is weighted by log(1 + visits) (a finished-state sample has none: visits 0); the value
    loss by the same with `net.outcome: leaf` and uniformly with `oracle`, and skips samples with no value target (NaN)."""
    settings = config.net
    if len(samples) < settings.min_samples:
        return None, {"reason": f"only {len(samples)} samples (net.min_samples {settings.min_samples})"}
    names = head_names(config)
    heads = len(names)
    oracle = settings.outcome == "oracle"
    held = np.array([is_validation_search(s["search"], settings.validation_fraction) for s in samples])
    if held.sum() < 5 or (~held).sum() < 5:
        return None, {"reason": f"too few searches to hold out ({int(held.sum())} validation samples)"}
    started, device = time.time(), resolve_device(settings.device)
    torch.manual_seed(settings.seed)
    rng = np.random.RandomState(settings.seed)
    model = PolicyValueModel(architecture(config), names)
    net = model.build()
    source = VALUE_SOURCE[settings.value_target]
    values = _value_targets(samples, source, heads)
    warm = bool(settings.warm_start and previous is not None and getattr(previous, "trained", True) and previous.arch == model.arch
                and previous.head_names == names)
    if warm:
        net.load_state_dict(previous.state)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nan_to_num(np.nanmean(values, axis=0), nan=0.5)
        with torch.no_grad():                                   # value heads start at the mean target
            net.value[2].bias.copy_(torch.from_numpy(_logit(mean)).float())
    net.to(device)
    visits = np.log1p(np.array([s["visits"] for s in samples], dtype=np.float64)).astype(np.float32)
    has_value = (~np.isnan(values).all(axis=1)).astype(np.float32)
    weights_p = visits
    weights_v = (np.ones_like(visits) if oracle else visits) * has_value
    train_idx, val_idx = np.flatnonzero(~held), np.flatnonzero(held)
    draw_w = _draw_weights(samples, train_idx)
    per_epoch = max(1, int(round(settings.epoch_fraction * len(train_idx))))
    draws = np.zeros(len(samples))
    optimizer = torch.optim.AdamW(net.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)

    def epoch_order():
        if draw_w is None:
            order = rng.permutation(train_idx)[:per_epoch]
        else:
            order = rng.choice(train_idx, size=per_epoch, replace=True, p=draw_w / draw_w.sum())
        np.add.at(draws, order, 1)
        return order

    def run(indices, training):
        net.train(training)
        order = epoch_order() if training else indices
        total = {"ce": 0.0, "mse": 0.0, "prior_ce": 0.0, "wp": 0.0, "wv": 0.0}
        for k in range(0, len(order), settings.batch_size):
            part = order[k:k + settings.batch_size]
            b = collate([samples[i] for i in part], device)
            wp = torch.from_numpy(weights_p[part]).to(device)
            wv = torch.from_numpy(weights_v[part]).to(device)
            v = torch.from_numpy(values[part]).to(device)
            with torch.set_grad_enabled(training):
                ce, mse = _losses(net, b, v)
                loss = (wp * ce).sum() / wp.sum().clamp_min(1e-9) + settings.value_weight * (wv * mse).sum() / wv.sum().clamp_min(1e-9)
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    optimizer.step()
            total["ce"] += float((wp * ce).sum())
            total["mse"] += float((wv * mse).sum())
            if not training:
                total["prior_ce"] += float((wp * _prior_ce(b, len(part))).sum())
            total["wp"] += float(wp.sum())
            total["wv"] += float(wv.sum())
        out = {"ce": total["ce"] / max(total["wp"], 1e-9), "mse": total["mse"] / max(total["wv"], 1e-9),
               "prior_ce": total["prior_ce"] / max(total["wp"], 1e-9)}
        out["loss"] = out["ce"] + settings.value_weight * out["mse"]
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        baseline = float(np.nan_to_num(np.nanmean(np.nanvar(values[val_idx], axis=0)), nan=0.0))   # MSE of predicting the mean, mean over heads
    reference = run(val_idx, False)
    best, best_state, stale, epochs, last = math.inf, None, 0, 0, reference
    for epoch in range(settings.epochs):
        run(train_idx, True)
        last = run(val_idx, False)
        epochs = epoch + 1
        if last["loss"] < best - 1e-5:
            best, stale = last["loss"], 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
        else:
            stale += 1
            if stale >= settings.patience:
                break
    if best_state is None:                                      # never improved on the starting point: keep it
        best_state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    final = run(val_idx, False)
    model.state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    del net, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
    per_outcome = {}
    for i in train_idx:
        key = samples[i].get("final", ("own", int(i)))
        per_outcome[key] = per_outcome.get(key, 0.0) + draws[i]
    outcome_draws = np.array(list(per_outcome.values()))
    meta = {"samples": len(samples), "train": int(len(train_idx)), "validation": int(len(val_idx)), "epochs": epochs, "warm_start": warm,
            "val_policy_ce": final["ce"], "val_prior_ce": final["prior_ce"], "val_value_mse": final["mse"],
            "val_value_baseline_mse": baseline, "heads": names, "value_target": settings.value_target, "outcome": settings.outcome,
            "exposure": float(draws[train_idx].sum() / len(train_idx)), "outcome_exposure": float(outcome_draws.mean()),
            "outcome_exposure_range": [float(outcome_draws.min()), float(outcome_draws.max())],
            "labelled_samples": int(has_value.sum()), "seconds": round(time.time() - started, 1), "run": config.run_name}
    logger.info("policy/value network: %d samples (%d with a value target), %d epochs, validation policy CE %.4f (prior %.4f), value MSE %.4f "
                "(mean-only %.4f), exposure %.2f draws per sample, %.0f s on %s", len(samples), meta["labelled_samples"], epochs, final["ce"],
                final["prior_ce"], final["mse"], baseline, meta["exposure"], meta["seconds"], device)
    return model, meta


# -------------------------------------------------------------------------------------------------- loading
_loaded = {}


def load_net(config):
    """(model, version) of the newest stored network of this run, (None, None) when there is none yet. Cached per process."""
    from learning.store import ModelStore

    store = ModelStore(config.run_path(config.paths.net_dir))
    version = store.latest()
    if version is None:
        return None, None
    key = (store.dir, version, store.digest(version))
    if key not in _loaded:
        for old in [k for k in _loaded if k[0] == store.dir]:
            del _loaded[old]
        _loaded[key] = store.load(version)
    model = _loaded[key]
    model.set_runtime(config.net)
    return model, version
