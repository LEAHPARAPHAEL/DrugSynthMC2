"""Shared helpers for the regression tests (seeded playouts, synthetic n-grams,
deterministic fake scorers)."""

import random
import zlib

from game.rules import NUMBERS
from settings.config import GameConfig

NGRAM_LEN = GameConfig.ngram_len
from game import smiles_gen as G
from scoring.base import WORKER, Scorer
from utils.sampling import softmax_choice


def ngram_context(st):
    """The n-gram context key State.heuristic() builds for the next move."""
    s = ""
    for i in range(NGRAM_LEN):
        if len(st.tokens) > NGRAM_LEN - i - 1:
            tok = st.tokens[-(NGRAM_LEN - i)]
            s += "X" if tok in NUMBERS else tok
    return s


def move_key(m):
    """The n-gram move symbol of a Move (same rules as State.heuristic())."""
    mv = "a"
    if m.double_bond:
        mv = "="
    if m.open_branch:
        mv = "("
    if m.close_branch:
        mv = ")"
    if m.ring != 0:
        mv = "X"
    if m.atom != " ":
        mv = m.atom
    if m.triple_bond:
        mv = "#"
    return mv


def build_ngram_table(n=150):
    """Synthetic n-gram table from n uniform random playouts (deterministic)."""
    G.State.NGRAMS = {}
    counts = {}
    for seed in range(n):
        random.seed(1000 + seed)
        st = G.State.new()
        while not st.terminal():
            moves = st.legal_moves()
            m = moves[int(len(moves) * random.random())]
            c = counts.setdefault(ngram_context(st), {})
            c[move_key(m)] = c.get(move_key(m), 0) + 1
            st.play(m)
    return {ctx: {mv: v / sum(d.values()) for mv, v in d.items()} for ctx, d in counts.items()}


def playout(seed, heuristic_weight):
    """One seeded random playout from the root state; returns the final State."""
    random.seed(seed)
    st = G.State.new()
    while not st.terminal():
        moves = st.legal_moves()
        i = int(len(moves) * random.random())
        if heuristic_weight:
            i = softmax_choice([heuristic_weight * st.heuristic(m) for m in moves])
        st.play(moves[i])
    return st


def fake_score(smiles):
    """Deterministic stand-in for a docking / synthesis score in [0, 1)."""
    return (zlib.crc32(smiles.encode()) % 100000) / 100000.0


class FakeSynthScorer(Scorer):
    """Deterministic stand-in for the AiZynthFinder scorer (lower = better)."""

    name = "aizynthfinder"
    failure_value = 1000.0
    kind = WORKER

    def score(self, state):
        return fake_score(state.to_smiles())


class FakeDockingScorer(Scorer):
    """Deterministic stand-in for the Vina scorer (lower = better)."""

    name = "vina"
    failure_value = 1000.0

    def score(self, state):
        return -10.0 * fake_score(state.to_smiles() + "|kd")


class CountingScorer(Scorer):
    """Wraps a scorer and counts real score() calls."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0
        for attr in ("name", "maximize", "kind", "failure_value"):
            setattr(self, attr, getattr(inner, attr))

    def score(self, state):
        self.calls += 1
        return self.inner.score(state)

    def cache_key_params(self):
        return self.inner.cache_key_params()


class ParallelDockingScorer(FakeDockingScorer):
    """FakeDockingScorer that may run in pool workers (importable by spawn workers)."""

    kind = WORKER


class FakeOracle:
    """Oracle stand-in for the campaign tests: `fake_target` = heavy atoms (a signal a fingerprint model can learn); `fail`
    lists SMILES it cannot label; `calls` records every batch."""

    name = "fake"
    columns = ("fake_target",)

    def __init__(self, fail=(), explode=False):
        from collections import defaultdict
        self.seconds, self.calls, self.fail, self.explode = defaultdict(float), [], set(fail), explode

    def label(self, smiles):
        from rdkit import Chem
        from oracles.base import OracleError
        if self.explode:
            raise OracleError("tool crashed")
        self.calls.append(list(smiles))
        return [{} if s in self.fail else {"fake_target": float(Chem.MolFromSmiles(s).GetNumHeavyAtoms())} for s in smiles]

    def close(self):
        pass


def die_once(task):
    """A search task for the pool tests: the worker running index 1 dies abruptly the first time (a marker file in the
    cwd remembers it), as a worker that crashed in a driver library would; everything else returns a molecule."""
    import os
    index, _ = task
    if index == 1 and not os.path.exists("worker_died"):
        open("worker_died", "w").close()
        os._exit(11)
    return {"index": index, "result": "CCO", "harvest": ["CCN"], "seconds": 0.1}
