"""Golden-master tests: pin the exact output of the move generator and of the
three search algorithms (seeded, with deterministic fake scorers) so a
refactor can be proven behaviour-preserving.

Regenerate ONLY when a behaviour change is intended and documented:

    DSMC_UPDATE_GOLDEN=1 python -m pytest tests/test_golden.py

The golden file was produced by the pre-cleanup code (2026-12-03, after the
correctness-bug round), when revNMCS, lazy NMCS and NRPA were three separate
methods. The merged engine reproduces them through configuration (see
`compute_golden_searches`: the keys are the old method names). The searches run
on the single-process path: the pool uses per-task seeds, so it is deliberately
not pinned here.
"""

import json
import os
import random

import pytest

from settings.config import Config
from search import nmcs
from search.base import make_search
from game import smiles_gen as G
from scoring import registry
from scoring.lipinski import LipinskiScorer

import helpers

GOLDEN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "baseline.json")
N_SEEDS = 40


@pytest.fixture
def table_ngrams():
    saved = G.State.NGRAMS
    G.State.NGRAMS = helpers.build_ngram_table()
    yield
    G.State.NGRAMS = saved


@pytest.fixture
def empty_ngrams():
    saved = G.State.NGRAMS
    G.State.NGRAMS = {}
    yield
    G.State.NGRAMS = saved


@pytest.fixture
def fake_scores(monkeypatch):
    """Deterministic, process-independent scores (synthesis and docking differ),
    injected through the scorer registry."""
    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: helpers.FakeSynthScorer())
    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: helpers.FakeDockingScorer())
    monkeypatch.setattr("settings.config.cpu_count", lambda: 1)


def _describe(state, lipinski=None):
    lipinski = lipinski or LipinskiScorer()
    c, n, o = state.atom_counts()
    return {
        "smiles": state.to_smiles(),
        "tokens": len(state.tokens),
        "lip": round(lipinski.score(state), 9),
        "atoms": [c, n, o],
    }


def _playouts(w):
    return [_describe(helpers.playout(seed, w)) for seed in range(N_SEEDS)]


def _playouts_with_targets(w):
    out = []
    for seed in range(N_SEEDS):
        st = helpers.playout(seed, w)
        out.append(round(LipinskiScorer(0.1, 0.25).score(st), 9))
    return out


def compute_golden_playouts():
    return {
        "table_w0": _playouts(0.0),
        "table_w1": _playouts(1.0),
        "table_w1_targets": _playouts_with_targets(1.0),
    }


def compute_golden_empty_playouts():
    return {"empty_w0": _playouts(0.0), "empty_w1": _playouts(1.0)}


# Old method -> merged-engine parameters (the equivalence map of the merge).
REVNMCS = dict(result="best-terminal", tie_break="none")
LAZY = dict(result="frame-best", tie_break="lipinski")


def compute_golden_searches():
    out = {}
    plain = LipinskiScorer()
    steered = LipinskiScorer(0.1, 0.25)

    def run(name, config, lipinski=plain, targets=(None, None)):
        random.seed(7)
        ctx = registry.ScorerContext(protein="ar", o_to_c_target=targets[0], n_to_c_target=targets[1])
        out[name] = _describe(make_search(config, ctx, f"golden_{name}").run(G.State.new()), lipinski)

    run("revnmcs_l1", Config(level=1, level_scorers={1: "lipinski"},
                                   best_secondary_scorer="aizynthfinder", **REVNMCS))
    for name, targets, lip in (("revnmcs_l2", (None, None), plain), ("revnmcs_l2_targets", (0.1, 0.25), steered)):
        run(name, Config(level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, **REVNMCS),
            lipinski=lip, targets=targets)
    for level in (1, 2):
        run(f"lazy_l{level}", Config(level=level, level_scorers={1: "aizynthfinder"}, prune_ratio=0.5,
                                           prune_playouts=1, prune_window=0, width=0, **LAZY))
    run("lazy_l2_sampled", Config(level=2, level_scorers={1: "aizynthfinder"}, prune_ratio=0.3,
                                        prune_playouts=2, prune_window=2, width=3, **LAZY))
    run("nrpa_l1", Config(algorithm="nrpa", level=1, scorer="vina"))
    return out


def _load():
    if os.path.exists(GOLDEN_PATH):
        with open(GOLDEN_PATH) as f:
            return json.load(f)
    return {}


def _save(data):
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    with open(GOLDEN_PATH, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.write("\n")


def _group(request_name, actual):
    """Compare (or, with DSMC_UPDATE_GOLDEN, store) one group of golden entries."""
    if os.environ.get("DSMC_UPDATE_GOLDEN"):
        data = _load()
        data[request_name] = actual
        _save(data)
        return
    golden = _load()
    assert request_name in golden, "golden/baseline.json is missing; run with DSMC_UPDATE_GOLDEN=1"
    for key, value in actual.items():
        assert value == golden[request_name][key], f"{request_name}/{key} drifted from the golden master"
    assert set(actual) == set(golden[request_name])


def test_golden_playouts_empty_table(empty_ngrams):
    _group("playouts_empty_table", compute_golden_empty_playouts())


def test_golden_playouts_with_table(table_ngrams):
    _group("playouts_table", compute_golden_playouts())


def test_golden_searches(empty_ngrams, fake_scores):
    _group("searches", compute_golden_searches())
