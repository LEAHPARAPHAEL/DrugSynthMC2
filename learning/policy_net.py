"""The persistent search policy as a NETWORK (`policy.model: network`, algorithm `sample`, generator `graph`).

The same objective as the table fit (`learning/policy_fit.py`): maximize  sum_molecules A_m x sum_steps log p(chosen move)  with
the size-adjusted advantage A_m of the oracle score, p = softmax(heuristic_weight x log prior + correction). The correction is not
a sum of table entries but the policy head of the AttentiveFP network of `learning/netpolicy.py`: it reads the UNFINISHED molecule
(the focus atom marked) and an embedding of the move's keys, so what one molecule teaches carries over to similar molecules that
share no table key. The correction is bounded (`net.logit_clip`, tanh) and starts at 0 (an untrained network IS the prior).

Fit: per molecule `policy.nodes` of its decisions (a random subset fixed by the SMILES, weighted by decisions / nodes so a long
molecule keeps its weight) become samples; the molecule's moves are replayed once and cached in shards (`<dir>/net_replays/`).
The network trains on the samples of the molecules not held out (`policy.holdout_fraction`, the same hash as the table fit), the
epoch with the best held-out objective wins and must beat the prior (correction 0), else there is no new version. Finally the
correction is multiplied by a scale in [0, 1.5] so that the mean KL divergence from the prior over the samples equals
`policy.kl_budget` (the strength of the policy, as in the table fit). The value head of the network is not used.

Sampling with it: `search/lockstep.py` (one network call per move step for all playouts of a chunk), `corrector` below.
"""

import glob
import hashlib
import json
import logging
import os
import random
import time
import zlib

import joblib
import numpy as np
import torch

from learning.neural import resolve_device
from learning.netpolicy import (PolicyValueModel, _forward, _prior_ce, architecture, collate, featurize, head_names, move_ids)
from learning.policy_fit import Steps, generator_digest, labelled_rows, policy_advantages, scale_to_budget, _heavy_atoms
from learning.store import ModelStore
from learning.trainer import is_holdout
from search.base import new_state
from search.policy import decode_sequence

logger = logging.getLogger(__name__)

SHARD_DIR = "net_replays"
MAX_SCALE = 1.5                      # the KL scaling never amplifies the fitted correction more than this


# ------------------------------------------------------------------------------------------------ sampling
def corrector(model):
    """The `corrections(states, codes)` function `search.lockstep` needs: one network call for all the states given."""
    buckets = model.arch["hash_buckets"]

    def corrections(states, codes):
        return model.infer(states, [move_ids(c, buckets) for c in codes], chunk=512)[0]
    return corrections


# ------------------------------------------------------------------------------------------------ replays
def _replay_digest(config):
    data = {"generator": generator_digest(config), "heuristic_weight": config.heuristic_weight, "nodes": config.policy.nodes,
            "buckets": config.net.hash_buckets}
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def replay_record(encoded, smiles, config):
    """{"n": decisions, "samples": [...]} of a molecule's recorded move sequence, or None when the generator refuses it. A sample is a
    decision as the network sees it (graph of the state, move keys, prior log-weights) with the chosen move as a one-hot target."""
    from graphgame.state import Move

    state, positions = new_state(), []
    try:
        for move in decode_sequence(encoded, Move):
            legal = state.legal_moves()
            if move not in legal:
                return None
            if len(legal) > 1:
                positions.append((state.clone(), legal, legal.index(move)))
            state.play(move)
    except Exception:
        logger.debug("replay failed", exc_info=True)
        return None
    if not state.terminal() or not positions:
        return None
    decisions, nodes = len(positions), config.policy.nodes
    if nodes and len(positions) > nodes:
        picked = sorted(random.Random(zlib.crc32(smiles.encode())).sample(range(len(positions)), nodes))
        positions = [positions[i] for i in picked]
    hw, buckets, samples = config.heuristic_weight, config.net.hash_buckets, []
    for step, legal, chosen in positions:
        x, edge_index, edge_attr, glob_features = featurize(step)
        beta = np.array([hw * p for p in step.move_log_priors()], dtype=np.float32) if hw else np.zeros(len(legal), dtype=np.float32)
        target = np.zeros(len(legal), dtype=np.float32)
        target[chosen] = 1.0
        samples.append({"x": x, "edge_index": edge_index.astype(np.int32), "edge_attr": edge_attr, "glob": glob_features,
                        "ids": move_ids(step.policy_codes(legal), buckets).astype(np.int32), "beta": beta, "target": target})
    return {"n": decisions, "samples": samples}


def _records(config, rows, directory):
    """The replay records of `rows` (None where the generator refuses the sequence), read from the shards or replayed now; new ones
    are written as one more shard."""
    folder = os.path.join(directory, SHARD_DIR, _replay_digest(config))
    known = {}
    for path in sorted(glob.glob(os.path.join(folder, "shard_*.joblib"))):
        try:
            known.update(joblib.load(path))
        except Exception:
            logger.warning("policy replay shard %s is unreadable: skipped", path)
    new = {}
    for row in rows:
        if row["smiles"] not in known:
            known[row["smiles"]] = new[row["smiles"]] = replay_record(row["meta"]["sequence"], row["smiles"], config)
    if new:
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"shard_{int(time.time() * 1000):d}.joblib")
        joblib.dump(new, path + ".tmp", compress=3)
        os.replace(path + ".tmp", path)
    return [known[row["smiles"]] for row in rows]


# ---------------------------------------------------------------------------------------------------- fit
class _KlSteps:
    """The decisions of the fit as flat arrays (`Steps` layout), with the network's corrections: `kl(scale)` is the mean KL divergence
    (nats per decision) of the policy `softmax(beta + scale x correction)` from the prior `softmax(beta)`."""
    log_softmax = Steps.log_softmax

    def __init__(self, betas, corrections):
        sizes = np.array([len(b) for b in betas])
        self.starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        self.step_of = np.repeat(np.arange(len(sizes)), sizes)
        self.beta = np.concatenate(betas).astype(np.float64)
        self.corr = np.concatenate(corrections).astype(np.float64)

    def kl(self, w, scale):
        prior = self.log_softmax(self.beta)
        logp = self.log_softmax(self.beta + scale * self.corr)
        return float(np.add.reduceat(np.exp(logp) * (logp - prior), self.starts).mean())


def _objective(network, samples, weight, device, size, molecules, prior=False):
    """sum_i weight_i x log p_i(chosen) / molecules over `samples` (no gradient): the held-out measure the epochs are compared by;
    `prior`: with the correction 0 (what the prior alone achieves)."""
    total = 0.0
    network.eval()
    with torch.no_grad():
        for k in range(0, len(samples), size):
            b = collate(samples[k:k + size], device)
            count = len(samples[k:k + size])
            w = torch.from_numpy(weight[k:k + size]).to(device)
            if prior:
                logp = -_prior_ce(b, count)
            else:
                logp = -_policy_ce(network, b, count)
            total += float((w * logp).sum())
    return total / molecules


def _policy_ce(network, b, count):
    """Per-sample cross-entropy of the target (the chosen move) under softmax(beta + correction)."""
    from torch_geometric.utils import softmax

    correction, _ = _forward(network, b)
    p = softmax(b["beta"] + correction, b["move_state"], num_nodes=count)
    return torch.zeros(count, device=correction.device).index_add_(0, b["move_state"], -b["target"] * torch.log(p.clamp_min(1e-12)))


def _corrections(network, samples, device, size):
    out = []
    network.eval()
    with torch.no_grad():
        for k in range(0, len(samples), size):
            part = samples[k:k + size]
            b = collate(part, device)
            correction, _ = _forward(network, b)
            cuts = np.cumsum([len(s["beta"]) for s in part])[:-1]
            out += [c.astype(np.float64) for c in np.split(correction.cpu().numpy(), cuts)]
    return out


def fit_policy_network(config, buffer, directory):
    """Returns (PolicyValueModel or None, meta); None (with meta["reason"]) when there is too little data, no signal or no held-out
    gain over the prior. Same selection of molecules, advantages and hold-out as the table fit."""
    settings, net, started = config.policy, config.net, time.time()
    rows, values, weights, meta, higher = labelled_rows(config, buffer)
    if len(rows) < settings.min_molecules:
        return None, {**meta, "reason": f"only {len(rows)} labelled molecules with a move sequence (policy.min_molecules {settings.min_molecules})"}
    records = _records(config, rows, directory)
    keep = [i for i, r in enumerate(records) if r is not None]
    meta["replay_failed"] = len(rows) - len(keep)
    if len(keep) < settings.min_molecules:
        return None, {**meta, "reason": f"only {len(keep)} sequences could be replayed"}
    smiles = [rows[i]["smiles"] for i in keep]
    advantage, why = policy_advantages(config, buffer, values[keep] * (1.0 if higher else -1.0), _heavy_atoms(smiles))
    if advantage is None:
        return None, {**meta, "reason": why}
    held = np.array([is_holdout(s, settings.holdout_fraction) for s in smiles])
    if held.sum() < 5 or (~held).sum() < 5:
        return None, {**meta, "reason": "too few molecules to hold out"}
    meta["audited"] = int((weights[keep] != 1.0).sum())

    samples, w_train, w_plain, is_held = [], [], [], []
    for j, i in enumerate(keep):
        record = records[i]
        factor = record["n"] / len(record["samples"])                # a molecule keeps its weight whatever number of decisions was sampled
        for sample in record["samples"]:
            samples.append(sample)
            w_train.append(advantage[j] * weights[keep[j]] * factor)
            w_plain.append(advantage[j] * factor)                    # the held-out check counts every molecule once
            is_held.append(held[j])
    w_train, w_plain, is_held = np.array(w_train, np.float32), np.array(w_plain, np.float32), np.array(is_held)
    train_idx, val_idx = np.flatnonzero(~is_held), np.flatnonzero(is_held)
    train_set, val_set = [samples[i] for i in train_idx], [samples[i] for i in val_idx]
    factors = np.array([records[i]["n"] / len(records[i]["samples"]) for i in keep for _ in records[i]["samples"]], np.float32)

    device = resolve_device(net.device)
    torch.manual_seed(net.seed)
    rng = np.random.RandomState(net.seed)
    model = PolicyValueModel(architecture(config), head_names(config))
    network = model.build()
    previous = ModelStore(directory).latest() if net.warm_start else None
    network_loaded = False
    if previous is not None:                                 # warm start from the newest stored version (the checkpoint of the last round)
        old = ModelStore(directory).load(previous)
        if isinstance(old, PolicyValueModel) and old.arch == model.arch and old.head_names == model.head_names:
            network.load_state_dict(old.state)
            network_loaded = True
    network.to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=net.learning_rate, weight_decay=net.weight_decay)
    held_molecules = int(held.sum())
    val_w = w_plain[val_idx]
    zero = _objective(network, val_set, val_w, device, net.batch_size, held_molecules, prior=True)
    best, best_state, best_epoch, stale = zero, None, 0, 0
    if previous is not None and network_loaded:             # a warm start: the previous checkpoint is itself a candidate (epoch 0)
        start = _objective(network, val_set, val_w, device, net.batch_size, held_molecules)
        if start > best + 1e-9:
            best, best_state = start, {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
    for epoch in range(1, net.epochs + 1):
        network.train()
        order = rng.permutation(len(train_set))
        for k in range(0, len(order), net.batch_size):
            part = order[k:k + net.batch_size]
            b = collate([train_set[i] for i in part], device)
            w = torch.from_numpy(w_train[train_idx][part]).to(device)
            norm = float(factors[train_idx][part].sum())
            loss = (w * _policy_ce(network, b, len(part))).sum() / max(norm, 1e-9)          # -sum A x log p, per decision
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
        value = _objective(network, val_set, val_w, device, net.batch_size, held_molecules)
        if value > best + 1e-9:
            best, best_epoch, stale = value, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
        else:
            stale += 1
            if stale >= net.patience:
                break
    meta.update(molecules_used=len(keep), samples=len(samples), holdout_prior=zero, holdout_fit=best, holdout_gain=best - zero,
                iterations=best_epoch)
    if best_state is None:
        return None, {**meta, "reason": "no epoch improved the held-out objective over the prior"}
    network.load_state_dict(best_state)
    betas = [s["beta"] for s in samples]
    steps = _KlSteps(betas, _corrections(network, samples, device, net.batch_size))
    scale = scale_to_budget(steps, None, settings.kl_budget, upper=MAX_SCALE)
    model.state = {k: v.detach().cpu() for k, v in best_state.items()}
    model.scale = scale
    del network, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
    meta.update(steps=len(samples), scale=scale, kl=steps.kl(None, scale), fit="advantage", model="network",
                entries=int(sum(v.numel() for v in model.state.values())), seconds=round(time.time() - started, 1))
    logger.info("policy network: %d molecules, %d samples, best epoch %d, held-out %.3f (prior %.3f), scale %.2f, KL %.3f, %.0f s on %s",
                len(keep), len(samples), best_epoch, best, zero, scale, meta["kl"], meta["seconds"], device)
    return model, meta
