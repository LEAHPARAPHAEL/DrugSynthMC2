"""The persistent search policy of the campaign: fitted from the labelled molecules of the buffer.

A molecule enters with the moves that built it (recorded by the searches, `meta["sequence"]` of its buffer row). The
construction is replayed through the generator, which gives at every decision the keys of all legal moves (`policy_codes`)
and the prior's log-probabilities; this is the data of the fit, kept compactly in a cache next to the policy versions
(only new molecules are replayed each round).

The fit maximizes  sum_molecules A_m x sum_steps log p(chosen move)  over the tables of `search.policy.Policy`, where
p = softmax(heuristic_weight x log prior + table entries) and the advantage A_m is the oracle score of the molecule minus
the mean score of the molecules within `size_window` heavy atoms (so a score that merely grows with size earns nothing),
in standard deviations, clipped. A positive advantage raises the probability of the molecule's moves, a negative one lowers
it. The objective is not bounded (pushing a bad molecule's moves to zero always "improves" it), so the fit is shrunk to the
prior (`l2`), stopped on held-out molecules, clipped (`max_weight`), and finally SCALED so that the mean KL divergence from
the prior over the buffer's own decisions equals `kl_budget`: the budget is the strength of the policy. (2026-12-11
experiment, evaluation/policy_test: at a KL of 0.1-0.2 nats per decision the sampled molecules score 1.7-2.1 GenScore
points better than prior playouts at equal heavy-atom count.)

The data are off-policy (molecules of earlier policies and of searches); the fit is an imitation of the better-than-baseline
molecules, not an exact policy gradient.

`policy.fit: soft` (2026-12-14) replaces the advantage weights by the soft target  pi*(x) ~ prior(x) exp(A(x) / tau): a weighted
maximum likelihood on the molecules with the self-normalised importance weights  exp(A / tau + log p0 - log p)  (p0 = the prior's, p =
the sampling policy's probability of the molecule's moves, stored by `algorithm: sample` in the buffer meta as `logp0` / `logp`; a
molecule without them counts as a prior sample), log-ratios clipped to +-`max_log_ratio`. Bad molecules are ignored, not pushed
down, and tau (in standard deviations of the size-adjusted score) sets how concentrated the target is: it is a distribution, not a
mode. The importance weights correct for HOW a molecule was sampled, not for WHICH sampled molecules were labelled (the surrogate's
shortlist): that selection bias stays. The KL budget only caps the fit (the scale is at most 1).
"""

import dataclasses
import hashlib
import json
import logging
import os
import time

import joblib
import numpy as np

from learning.baseline import SizeBaseline
from learning.rewards import product_rewards, training_values
from learning.trainer import is_holdout
from search.base import new_state
from search.policy import TABLES, Policy, decode_sequence
from settings.config import POLICY_PRODUCT

logger = logging.getLogger(__name__)

NO_NEW_POLICY = "no_new_policy"
CACHE_FILE = "replays.joblib"
MAX_STALL = 5                        # fit iterations without a better held-out objective before stopping


# --------------------------------------------------------------------------------------------- replays
class Replays:
    """Replays of molecules' move sequences, as compact arrays, with a vocabulary of table keys (id = position).

    record = (ids (moves, tables) int32, log prior (moves,) float32, start of every step with >= 2 legal moves (steps,) int32,
    index of the chosen move within its step (steps,) int32); None for a sequence the generator refuses (kept, so it is
    not tried again). The cache is valid for one generator configuration (`digest`)."""

    def __init__(self, directory, digest):
        self.path = os.path.join(directory, CACHE_FILE)
        self.digest = digest
        self.keys = tuple([] for _ in TABLES)          # the table keys, by id
        self.ids = tuple({} for _ in TABLES)           # key -> id
        self.records = {}
        if os.path.isfile(self.path):
            try:
                saved = joblib.load(self.path)
            except Exception:
                logger.warning("policy replay cache %s is unreadable: starting empty", self.path)
                saved = None
            if saved and saved["digest"] == digest:
                self.keys, self.records = saved["keys"], saved["records"]
                self.ids = tuple({key: i for i, key in enumerate(table)} for table in self.keys)
            elif saved:
                logger.info("policy replay cache was made for another generator configuration: starting empty")

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        joblib.dump({"digest": self.digest, "keys": self.keys, "records": self.records}, self.path + ".tmp")
        os.replace(self.path + ".tmp", self.path)

    def _id(self, table, key):
        found = self.ids[table].get(key)
        if found is None:
            found = self.ids[table][key] = len(self.keys[table])
            self.keys[table].append(key)
        return found

    def replay(self, encoded):
        """The record of an encoded move sequence, or None when the generator does not accept it (another generator
        version, a damaged row)."""
        from graphgame.state import Move
        state = new_state()
        ids, logp, starts, chosen = [], [], [], []
        try:
            for move in decode_sequence(encoded, Move):
                legal = state.legal_moves()
                if move not in legal:
                    return None
                if len(legal) > 1:
                    starts.append(len(logp))
                    chosen.append(legal.index(move))
                    ids.extend(tuple(self._id(t, code[t]) for t in range(len(TABLES))) for code in state.policy_codes(legal))
                    logp.extend(state.move_log_priors())
                state.play(move)
        except Exception:
            logger.debug("replay failed", exc_info=True)
            return None
        if not state.terminal():
            return None
        return (np.array(ids, dtype=np.int32).reshape(-1, len(TABLES)), np.array(logp, dtype=np.float32),
                np.array(starts, dtype=np.int32), np.array(chosen, dtype=np.int32))

    def get(self, smiles, encoded):
        if smiles not in self.records:
            self.records[smiles] = self.replay(encoded)
        return self.records[smiles]


def generator_digest(config):
    """What the cached replays depend on: the generator and its (fitted) tables."""
    from graphgame import runtime
    data = {"generator": config.generator, "graph": {k: v for k, v in dataclasses.asdict(config.graph).items() if k != "state_cache"}, "version": runtime.VERSION, "tables": list(TABLES)}
    return hashlib.sha1(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ------------------------------------------------------------------------------------------ advantages
def size_baseline(reward, heavy_atoms, window):
    """For every molecule, the mean reward of the molecules with `window` heavy atoms more or fewer (itself included)."""
    top = int(heavy_atoms.max()) + 1
    total = np.concatenate([[0.0], np.cumsum(np.bincount(heavy_atoms, reward, top))])
    count = np.concatenate([[0.0], np.cumsum(np.bincount(heavy_atoms, minlength=top))])
    low, high = np.clip(heavy_atoms - window, 0, top), np.clip(heavy_atoms + window + 1, 0, top)
    return (total[high] - total[low]) / (count[high] - count[low])


def advantages(reward, heavy_atoms, window, limit):
    """(reward - size baseline) in standard deviations, clipped to +-limit; None when every molecule scores the same."""
    residual = reward - size_baseline(reward, heavy_atoms, window)
    spread = residual.std()
    if spread < 1e-9:
        return None
    return np.clip(residual / spread, -limit, limit)


def anchored_advantages(reward, heavy_atoms, baseline, limit):
    """(reward - the reference playouts' score at that size) in standard deviations, clipped; the baseline does not move with the data."""
    residual = reward - baseline(heavy_atoms)
    spread = residual.std()
    if spread < 1e-9:
        return None
    return np.clip(residual / spread, -limit, limit)


def policy_advantages(config, buffer, reward, heavy_atoms):
    """(advantage or None, reason). `policy.baseline: window` = the mean of the fitted molecules themselves at that size (moves with the
    policy); `reference` = the buffer's round-0 playouts (the prior's own molecules, `reference_baseline`), a fixed target."""
    settings = config.policy
    if settings.baseline == "window":
        adv = advantages(reward, heavy_atoms, settings.size_window, settings.max_advantage)
        return adv, "every molecule scores the same at its size"
    baseline = reference_baseline(config, buffer)
    if baseline is None:
        return None, f"fewer than {settings.baseline_min} round-0 playouts to anchor the baseline (policy.baseline: reference)"
    adv = anchored_advantages(reward, heavy_atoms, baseline, settings.max_advantage)
    return adv, "every molecule scores the same as the reference at its size"


def soft_weights(advantage, log_ratio, tau, max_log_ratio, audit_weight=None):
    """The weights of the soft-target fit: self-normalised (mean 1) importance weights  exp(advantage / tau + log p0 - log p)
    towards the target  pi* ~ prior x exp(advantage / tau). `log_ratio` = log p0 - log p of every molecule's moves under the prior and under
    the policy that sampled it (0 when unknown: treated as a prior sample), clipped to +-`max_log_ratio` (a long sequence's ratio
    varies by many nats: unclipped, a few molecules would carry the whole fit). An audited molecule counts `audit_weight` times."""
    z = advantage / tau + np.clip(log_ratio, -max_log_ratio, max_log_ratio)
    w = np.exp(z - z.max())
    if audit_weight is not None:
        w = w * audit_weight
    return w * len(w) / w.sum()


def effective_sample_size(w):
    """(sum w)^2 / sum w^2: how many equally weighted molecules the weights are worth."""
    return float(w.sum() ** 2 / (w ** 2).sum())


# --------------------------------------------------------------------------------------------------- fit
class Steps:
    """The decisions of a set of molecules as flat arrays (one entry per legal move), with the molecule's advantage per step."""

    def __init__(self, records, advantage, hw, columns=None):
        ids, logp, starts, chosen, sizes, step_adv = [], [], [], [], [], []
        offset = 0
        for (r_ids, r_logp, r_starts, r_chosen), a in zip(records, advantage):
            ids.append(r_ids)
            logp.append(r_logp)
            starts.append(r_starts + offset)
            chosen.append(r_starts + offset + r_chosen)
            step_adv.append(np.full(len(r_starts), a))
            offset += len(r_logp)
        self.ids = np.concatenate(ids).astype(np.int64)
        if columns is not None:
            self.ids = self.ids[:, columns]            # the tables in use
        self.beta = hw * np.concatenate(logp).astype(np.float64)
        self.starts = np.concatenate(starts).astype(np.int64)
        self.chosen = np.concatenate(chosen).astype(np.int64)
        self.adv = np.concatenate(step_adv)
        self.step_of = np.repeat(np.arange(len(self.starts)), np.diff(np.append(self.starts, len(self.beta))))
        self.molecules = len(records)

    def logits(self, w, scale=1.0):
        return self.beta + scale * sum(w[t][self.ids[:, t]] for t in range(len(w)))

    def log_softmax(self, z):
        top = np.maximum.reduceat(z, self.starts)
        lse = top + np.log(np.add.reduceat(np.exp(z - top[self.step_of]), self.starts))
        return z - lse[self.step_of]

    def objective(self, w):
        """Mean over molecules of  advantage x log-probability of the molecule's moves  under the policy `w`."""
        logp = self.log_softmax(self.logits(w))[self.chosen]
        return float((self.adv * logp).sum() / self.molecules)

    def kl(self, w, scale):
        """Mean KL divergence (nats per decision) of the policy `scale x w` from the prior."""
        prior = self.log_softmax(self.beta)
        logp = self.log_softmax(self.logits(w, scale))
        return float(np.add.reduceat(np.exp(logp) * (logp - prior), self.starts).mean())


def _newton(steps, w, l2, max_weight, tables):
    """One damped diagonal-Newton step on the weighted log-likelihood (the curvature uses |advantage|, so negative
    advantages cannot make it negative), shrinking towards the prior. Updates `w` in place."""
    p = np.exp(steps.log_softmax(steps.logits(w)))
    gradient = -p
    gradient[steps.chosen] += 1.0
    gradient *= steps.adv[steps.step_of]
    curvature = np.abs(steps.adv)[steps.step_of] * p * (1.0 - p)
    for t in range(len(tables)):
        g = np.bincount(steps.ids[:, t], gradient, tables[t]) - l2 * w[t]
        h = np.bincount(steps.ids[:, t], curvature, tables[t]) + l2
        w[t] = np.clip(w[t] + 0.5 * g / h, -max_weight, max_weight)


def fit_weights(train, test, tables, settings):
    """(weights, best iteration, held-out objective of the prior, of the best iteration): iterate on `train`, keep the
    iteration with the best objective on `test`."""
    w = [np.zeros(n) for n in tables]
    zero = test.objective(w)
    best, best_w, best_it, stall = zero, [x.copy() for x in w], 0, 0
    for it in range(1, settings.iterations + 1):
        _newton(train, w, settings.l2, settings.max_weight, tables)
        value = test.objective(w)
        if value > best:
            best, best_w, best_it, stall = value, [x.copy() for x in w], it, 0
        else:
            stall += 1
            if stall >= MAX_STALL:
                break
    return best_w, best_it, zero, best


def scale_to_budget(steps, w, budget, upper=1.5):
    """The factor s in [0, upper] for which the mean KL of the policy `s x w` from the prior is `budget` (bisection: the
    KL grows with s)."""
    if steps.kl(w, upper) <= budget:
        return upper
    low, high = 0.0, upper
    for _ in range(18):
        mid = (low + high) / 2
        if steps.kl(w, mid) < budget:
            low = mid
        else:
            high = mid
    return low


def gain_over_reference(buffer, target, higher, smiles, window, min_reference=100):
    """How much better (in units of `target`, direction applied) the labelled molecules `smiles` score than the prior's own
    playouts (the buffer's round-0 molecules) of the same size (+-`window` heavy atoms); None when there are fewer than
    `min_reference` such playouts or no molecule has a reference of its size. This is the measure of a loop that works."""
    sign = 1.0 if higher else -1.0
    ref = [(r["smiles"], sign * r["values"][target]) for r in buffer.rows() if r["source"].startswith("round0:") and target in r["values"]]
    new = [(s, sign * r["values"][target]) for s in smiles for r in [buffer.row(s)] if r and target in r["values"]]
    if len(ref) < min_reference or not new:
        return None
    ref_size, ref_value = _heavy_atoms([s for s, _ in ref]), np.array([v for _, v in ref])
    sizes, values = _heavy_atoms([s for s, _ in new]), np.array([v for _, v in new])
    gains = [v - ref_value[np.abs(ref_size - h) <= window].mean() for h, v in zip(sizes, values) if (np.abs(ref_size - h) <= window).any()]
    return float(np.mean(gains)) if gains else None


def _heavy_atoms(smiles):
    from rdkit import Chem
    return np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles], dtype=np.int64)


def _target_rewards(config, rows, label):
    """(rows, values) of `rows` on the policy target: the label (an audited molecule: its audit label) or, `policy.target: product`, the
    search's own reward on the labelled molecules; rows without a value are dropped. Also returns the training weights."""
    rows, values, weights = training_values(rows, label, config.audit)
    if config.policy_target() == POLICY_PRODUCT:   # the search's own reward on the labelled molecules (exact columns + the label)
        rewards = product_rewards(config.policy_components(), config.product.floor, rows, values)
        ok = np.isfinite(rewards)
        rows, values, weights = [r for r, k in zip(rows, ok) if k], rewards[ok], weights[ok]
    return rows, values, weights


def _label(config):
    target = config.policy_target()
    return config.surrogate.target if target == POLICY_PRODUCT else target


def labelled_rows(config, buffer):
    """(rows, values, weights, meta, higher): the buffer rows that have a recorded move sequence and the policy target, the target
    value of every row (an audited molecule: its audit label; `policy.target: product`: the search's own reward), its training weight
    and the first fields of the fit's meta. Shared by the table fit and the network fit (`learning/policy_net.py`)."""
    target, higher = config.policy_target(), config.policy_higher_is_better()
    if higher is None:
        raise ValueError(f"policy.maximize must be set: the direction of the column {target!r} is unknown")
    rows, values, weights = _target_rewards(config, [r for r in buffer.rows() if r["meta"].get("sequence")], _label(config))
    if config.policy.window_rounds and rows:      # the newest K rounds (counted from the newest round that has a molecule)
        newest = max(r["round"] for r in rows)
        inside = np.array([r["round"] > newest - config.policy.window_rounds for r in rows])
        rows, values, weights = [r for r, k in zip(rows, inside) if k], values[inside], weights[inside]
    meta = {"target": target, "higher_is_better": higher, "run": config.run_name, "molecules": len(rows),
            "baseline": config.policy.baseline}
    return rows, values, weights, meta, higher


def reference_baseline(config, buffer):
    """`SizeBaseline` of the policy target over the buffer's round-0 playouts (the prior's own molecules, whatever the window), direction
    applied; None when there are fewer than `policy.baseline_min`. The reference needs no move sequence."""
    rows = [r for r in buffer.rows() if r["source"].startswith("round0:")]
    if len(rows) < config.policy.baseline_min:
        return None
    rows, values, _ = _target_rewards(config, rows, _label(config))
    if len(rows) < config.policy.baseline_min:
        return None
    higher = config.policy_higher_is_better()
    reward = values * (1.0 if higher else -1.0)
    return SizeBaseline.fit(_heavy_atoms([r["smiles"] for r in rows]), reward, window=config.policy.size_window,
                            min_count=config.policy.baseline_min)


def fit_policy(config, buffer, directory):
    """Fit the policy on the buffer's molecules that have the policy target and a recorded move sequence.
    Returns (Policy or None, meta): None (with meta["reason"]) when there is too little data, no signal or no held-out gain.
    `policy.model: network` fits the policy network instead (`learning/policy_net.py`)."""
    if config.policy.model == "network":
        from learning.policy_net import fit_policy_network
        return fit_policy_network(config, buffer, directory)
    settings, started = config.policy, time.time()
    rows, values, weights, meta, higher = labelled_rows(config, buffer)
    if len(rows) < settings.min_molecules:
        return None, {**meta, "reason": f"only {len(rows)} labelled molecules with a move sequence (policy.min_molecules {settings.min_molecules})"}

    replays = Replays(directory, generator_digest(config))
    records = [replays.get(r["smiles"], r["meta"]["sequence"]) for r in rows]
    replays.save()
    keep = [i for i, rec in enumerate(records) if rec is not None and len(rec[2])]
    meta["replay_failed"] = len(rows) - len(keep)
    if len(keep) < settings.min_molecules:
        return None, {**meta, "reason": f"only {len(keep)} sequences could be replayed"}
    smiles = [rows[i]["smiles"] for i in keep]
    reward = values[keep] * (1.0 if higher else -1.0)       # an audited molecule: the audit label on the target's scale
    heavy = _heavy_atoms(smiles)
    advantage, why = policy_advantages(config, buffer, reward, heavy)
    if advantage is None:
        return None, {**meta, "reason": why}
    plain = advantage                                        # the held-out check counts every molecule once ...
    advantage = advantage * weights[keep]                    # ... the fit gives an audited molecule `audit.weight` times the say
    meta["audited"] = int((weights[keep] != 1.0).sum())
    soft = settings.fit == "soft"
    logged = [("logp" in rows[i]["meta"] and "logp0" in rows[i]["meta"]) for i in keep]
    log_ratio = np.array([rows[i]["meta"]["logp0"] - rows[i]["meta"]["logp"] if ok else 0.0 for i, ok in zip(keep, logged)])
    audit_weight = weights[keep]
    hw = config.heuristic_weight
    held = np.array([is_holdout(s, settings.holdout_fraction) for s in smiles])
    if held.sum() < 5 or (~held).sum() < 5:
        return None, {**meta, "reason": "too few molecules to hold out"}

    active = [t for t, name in enumerate(TABLES) if config.gnrpa.rates[name] > 0]      # `gnrpa.rates`: a table with rate 0 is not fitted

    def steps_of(mask, counted_once=False):
        """The decisions of the molecules in `mask` with their weights: the advantage (the fit) or, `soft`, the importance weights of the
        target prior x exp(advantage / tau), self-normalised within the set."""
        if soft:
            # centred (mean 0): the plain weighted likelihood has a mean-1 part that only fits noise (held-out gain about 0 in
            # the test); subtracting the mean is a control variate, the target's expected gradient is unchanged
            weight = soft_weights(plain[mask], log_ratio[mask], settings.tau, settings.max_log_ratio,
                                  None if counted_once else audit_weight[mask]) - 1.0
        else:
            weight = (plain if counted_once else advantage)[mask]
        return Steps([records[keep[i]] for i in np.where(mask)[0]], weight, hw, active)

    tables = [len(replays.keys[t]) for t in active]
    train, test = steps_of(~held), steps_of(held, counted_once=True)
    _, best_it, zero, best = fit_weights(train, test, tables, settings)
    meta.update(molecules_used=len(keep), holdout_prior=zero, holdout_fit=best, holdout_gain=best - zero, iterations=best_it)
    if best_it == 0:
        return None, {**meta, "reason": "no iteration improved the held-out objective"}
    allsteps = steps_of(np.ones(len(smiles), bool))
    w = [np.zeros(n) for n in tables]
    for _ in range(best_it):
        _newton(allsteps, w, settings.l2, settings.max_weight, tables)
    scale = scale_to_budget(allsteps, w, settings.kl_budget, upper=1.0 if soft else 1.5)      # soft: the budget only caps the fit
    if soft:
        everyone = soft_weights(plain, log_ratio, settings.tau, settings.max_log_ratio, audit_weight)
        meta.update(fit="soft", tau=settings.tau, ess=effective_sample_size(everyone), with_logp=int(sum(logged)),
                    ratio_clipped=float((np.abs(log_ratio) > settings.max_log_ratio).mean()), log_ratio_mean=float(log_ratio.mean()))
    meta.update(steps=int(len(allsteps.starts)), scale=scale, kl=allsteps.kl(w, scale), seconds=round(time.time() - started, 1))
    policy = Policy(tuple({replays.keys[t][i]: float(scale * w[active.index(t)][i]) for i in np.nonzero(w[active.index(t)])[0]} if t in active else {}
                          for t in range(len(TABLES))))
    meta["entries"] = len(policy)
    return policy, meta
