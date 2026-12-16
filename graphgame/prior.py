"""The playout prior of the graph generator: what the reference molecules do in each situation, by counting.

This is the graph counterpart of the n-gram table. The context is not the last three tokens but the focus atom's
neighbourhood as it stands (symbol, charge, the neighbours it already has), and what is counted is the move made
there when the reference molecules are rebuilt by the generator itself (evaluation.reach_graph: breadth-first, the
same moves and the same focus discipline), so the contexts are exactly the ones a playout meets.

  P(signature | focus context)   backed off from the full neighbourhood to (symbol, charge, number of bonds) to
                                 the global frequency, interpolated with additive weights
  signature                      atom (element, charge, bond) / unit (classes) / fuse (classes) /
                                 close (ring size, bond) / advance; moves that share a signature share its
                                 probability equally (several partners of the same ring size, several attach positions)
  STOP hazard                    when STOP is legal: P(stop | weight in 25 Da bins) counted over the decisions of the
                                 replays, pushed up from `stop_ramp_start * max_mol_weight` by `stop_ramp_strength`
                                 log-odds at the maximum (the owner asked that a molecule approaching the maximum
                                 is encouraged to end); the other moves get log(1 - hazard)

Nothing here forbids anything: the values are log-weights for `heuristic_weight` (0 = uniform over the legal
moves). A move never seen gets a small floor, not zero.
"""

import json
import logging
import math
import multiprocessing
from bisect import bisect_right
from collections import Counter

from graphgame.model import canonical_tail

logger = logging.getLogger(__name__)

BIN = 25.0                    # Da per bin of the STOP hazard
BETA = 3.0                    # weight of the coarser context when a context has been seen n times: n / (n + BETA)
FLOOR = 0.2                   # pseudo-count of every signature in the global distribution


def signature(state, move, tree=None):
    """What a move is, without which atom it concerns (see the module docstring)."""
    kind = move.kind
    if kind == "atom":
        return ("atom", move.a, move.b, move.c)
    if kind == "unit":
        return ("unit", state.UNITS[move.a].classes)
    if kind == "fuse":
        return ("fuse", canonical_tail(move.a))
    if kind == "close":
        tree = tree or state._paths_from(state.focus)
        return ("close", tree[move.a][0] + 1, move.b)
    return (kind,)


def signatures(state, moves):
    """(sigs, counts): the signature of every move (None for STOP; the first atom has none) and how many moves have each.
    Moves with equal signatures get the SAME object (callers work per distinct object: `counts` and the per-call caches are keyed
    by `id`). Kept in the state's decision entry (shared by equal states): the prior and the policy codes of one decision both need them."""
    entry = state._entry
    shared = entry is not None and (moves is entry.moves or moves == entry.moves)
    if shared and entry.sigs is not None:
        return entry.sigs, entry.counts
    context_known = state.focus < len(state.el)
    tree = state._paths_from(state.focus) if context_known and any(m.kind == "close" for m in moves) else None
    seen, sigs, counts = {}, [], {}
    for move in moves:
        if move.kind == "stop":
            sigs.append(None)
            continue
        sig = signature(state, move, tree)
        sig = seen.setdefault(sig, sig)
        sigs.append(sig)
        counts[id(sig)] = counts.get(id(sig), 0) + 1
    if shared:
        entry.sigs, entry.counts = sigs, counts
    return sigs, counts


def coarse(key):
    """(symbol, charge, number of bonds) of a partial atom environment."""
    return (key[0], key[1], len(key[2]))


def weight_bin(weight) -> int:
    return int(weight // BIN)


def shape_buckets(state) -> tuple:
    """Coarse features of the molecule built so far (`graph.shape_features`, bucketed by `graph.shape_bins`): the part of the
    state that no focus environment can see, e.g. (heavy atoms 16-21, 1 ring) -> (2, 1)."""
    cfg, out = state.CFG, []
    for name in cfg.shape_features:
        if name == "size":
            value = len(state.el)
        elif name == "rings":
            value = len(state.rings)
        elif name == "aromatic":
            value = sum(1 for ring in state.rings if all(state.el[i].islower() for i in ring))
        else:                                    # frontier: atoms ahead of the focus (still to be grown)
            value = max(len(state.el) - state.focus, 0)
        out.append(bisect_right(cfg.shape_bins[name], value))
    return tuple(out)


def move_class(move, sig) -> tuple:
    """The kind of a move, coarser than its signature: atom -> its element, close -> the ring size, others -> the kind."""
    kind = sig[0]
    if kind == "atom":
        return (kind, sig[1])
    if kind == "close":
        return (kind, sig[1])
    return (kind,)


def policy_codes(state, moves) -> list:
    """The four table keys (global, coarse, full, shape) of every legal move, for the adaptive policy of GNRPA (search/policy.py).

    global = the move's signature, coarse = (coarse focus environment, signature), full = (focus environment, signature):
    the same contexts as the prior's back-off levels (about 130 / 1 100 / 5 700 keys met). shape = (kind of move, coarse
    features of the whole molecule: `shape_buckets`): about 200 keys, the global structure the local contexts cannot see.
    STOP depends on the weight, not on the focus: its keys are the weight bin of 25 Da (full) and of 100 Da (coarse). The
    first atom is keyed by its type."""
    if not state.el:
        return [(("start", m.a, m.b),) * 4 for m in moves]
    buckets = shape_buckets(state)
    context = state._key(state.focus) if state.focus < len(state.el) else None
    sigs, _ = signatures(state, moves)
    coarse_context = coarse(context) if context is not None else None
    by_signature, stop_code, out = {}, None, []
    for move, sig in zip(moves, sigs):
        if sig is None:                                  # STOP (the weight bin is the same for every STOP of the state)
            if stop_code is None:
                bucket = weight_bin(state.mol_weight())
                stop_code = (("stop",), ("stop", bucket // 4), ("stop", bucket), (("stop",), buckets))
            out.append(stop_code)
            continue
        code = by_signature.get(id(sig))                 # equal signatures: one code tuple, shared
        if code is None:
            code = by_signature[id(sig)] = (sig, (coarse_context, sig), (context, sig), (move_class(move, sig), buckets))
        out.append(code)
    return out


def observe(state, move, legal):
    """One replay decision, as plain data: (context, signature, STOP legal, weight bin)."""
    stop_legal = any(m.kind == "stop" for m in legal)
    context = state._key(state.focus) if state.focus < len(state.el) and move.kind != "stop" else None
    bucket = weight_bin(state.mol_weight()) if stop_legal else None
    return (context, signature(state, move), stop_legal, bucket)


def _count_chunk(args):
    """Worker: rebuild a chunk of molecules and count the decisions."""
    from evaluation.reach_graph import build
    from graphgame.state import GraphState
    model, cfg, smiles = args
    GraphState.configure(model, cfg)
    counts = Prior.empty_counts()
    built = 0
    for s in smiles:
        ok, _, events = build(s, GraphState, observe=observe)
        if ok:
            built += 1
            _add_events(counts, events)
    return counts, built, len(smiles)


def _add_events(counts, events):
    for context, sig, stop_legal, bucket in events:
        if sig[0] == "start":                   # the first atom is not counted from the replays (their root is a choice of the harness)
            continue
        if sig[0] == "stop":
            counts["stop_yes"][bucket] += 1
            counts["stop_legal"][bucket] += 1
            continue
        if stop_legal:
            counts["stop_legal"][bucket] += 1
        counts["full"][(context, sig)] += 1
        counts["context"][context] += 1
        counts["coarse"][(coarse(context), sig)] += 1
        counts["coarse_context"][coarse(context)] += 1
        counts["global"][sig] += 1


class Prior:
    MEMO_MAX = 500_000

    def __init__(self, counts, cfg=None):
        self.counts = counts
        self._memo = {}
        counts.setdefault("start", Counter())
        self.stop_ramp_start = cfg.stop_ramp_start if cfg else 0.8
        self.stop_ramp_strength = cfg.stop_ramp_strength if cfg else 5.0
        self.max_weight = cfg.max_mol_weight if cfg else 800.0
        self.total = sum(counts["global"].values())
        legal = sum(counts["stop_legal"].values())
        self.stop_rate = (sum(counts["stop_yes"].values()) / legal) if legal else 0.01

    def __getstate__(self):
        return {**self.__dict__, "_memo": {}}

    @staticmethod
    def empty_counts():
        return {k: Counter() for k in ("full", "context", "coarse", "coarse_context", "global", "stop_yes", "stop_legal", "start")}

    # ------------------------------------------------------------------ fitting

    @classmethod
    def fit(cls, model, cfg, smiles, workers: int = 1, chunk: int = 200) -> "Prior":
        """Count the decisions of the generator rebuilding `smiles` (the unreachable ones are skipped)."""
        smiles = list(smiles)
        chunks = [(model, cfg, smiles[i:i + chunk]) for i in range(0, len(smiles), chunk)]
        counts, built = cls.empty_counts(), 0
        if workers > 1 and len(chunks) > 1:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                results = pool.map(_count_chunk, chunks)
        else:
            results = [_count_chunk(c) for c in chunks]
        for part, ok, _ in results:
            built += ok
            for name in counts:
                counts[name].update(part[name])
        counts["start"] = Counter(model.start_counts)            # molecules with a non-aromatic atom of each type
        logger.info("prior fitted on %d of %d molecules (%d decisions)", built, len(smiles), sum(counts["global"].values()))
        prior = cls(counts, cfg)
        prior.molecules = built
        return prior

    # ------------------------------------------------------------------ probabilities

    def probability(self, context, sig) -> float:
        """P(signature | context), backed off twice."""
        c = self.counts
        p0 = (c["global"].get(sig, 0) + FLOOR) / (self.total + FLOOR * 60)
        k2 = coarse(context)
        n2 = c["coarse_context"].get(k2, 0)
        p1 = (c["coarse"].get((k2, sig), 0) + BETA * p0) / (n2 + BETA)
        n3 = c["context"].get(context, 0)
        return (c["full"].get((context, sig), 0) + BETA * p1) / (n3 + BETA)

    def stop_hazard(self, weight) -> float:
        b = weight_bin(weight)
        legal, yes = self.counts["stop_legal"].get(b, 0), self.counts["stop_yes"].get(b, 0)
        h = (yes + 20 * self.stop_rate) / (legal + 20)
        h = min(max(h, 1e-6), 1 - 1e-6)
        start = self.stop_ramp_start * self.max_weight
        if weight > start:
            ramp = min(1.0, (weight - start) / max(self.max_weight - start, 1e-9))
            h = 1 / (1 + math.exp(-(math.log(h / (1 - h)) + self.stop_ramp_strength * ramp)))
        return min(max(h, 1e-6), 1 - 1e-6)

    def log_priors(self, state, moves) -> list:
        """One log-weight per legal move (same order)."""
        n = len(state.el)
        if n == 0:                                            # the first atom: by how many reference molecules contain such an atom
            weights = [self.counts["start"].get((m.a, m.b), 0) + 1.0 for m in moves]
            total = sum(weights)
            return [math.log(w / total) for w in weights]
        context = state._key(state.focus) if state.focus < n else None
        sigs, counts = signatures(state, moves)
        stop_legal = any(m.kind == "stop" for m in moves)
        if stop_legal:
            h = self.stop_hazard(state.mol_weight())
        out, by_signature = [], {}
        log_continue = math.log(1 - h) if stop_legal else 0.0
        for move, sig in zip(moves, sigs):
            if sig is None:
                out.append(math.log(h))
                continue
            value = by_signature.get(id(sig))            # equal signatures have equal values
            if value is None:
                value = by_signature[id(sig)] = self._log_probability(context, sig) - math.log(counts[id(sig)]) + log_continue
            out.append(value)
        return out

    def _log_probability(self, context, sig) -> float:
        """log P(signature | context), memoized (the counts do not change once the prior is built)."""
        key = (context, sig)
        value = self._memo.get(key)
        if value is None:
            if len(self._memo) >= self.MEMO_MAX:
                self._memo.clear()
            value = self._memo[key] = math.log(self.probability(context, sig))
        return value

    # ------------------------------------------------------------------ persistence (human readable)

    def to_json(self, path):
        data = {name: [[repr(k), v] for k, v in sorted(c.items(), key=lambda kv: repr(kv[0]))] for name, c in self.counts.items()}
        with open(path, "w") as handle:
            json.dump(data, handle)

    @classmethod
    def from_json(cls, path, cfg=None) -> "Prior":
        import ast
        with open(path) as handle:
            data = json.load(handle)
        counts = {name: Counter({ast.literal_eval(k): v for k, v in items}) for name, items in data.items()}
        return cls(counts, cfg)
