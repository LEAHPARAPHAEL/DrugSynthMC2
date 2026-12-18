"""Unit tests for the scoring layer (scoring)."""

import math
import pickle

import pytest

from scoring.base import FAILED_DOCKING_SCORE, FAILED_SYNTHESIS_SCORE
from game import smiles_gen as G
from scoring import registry
from scoring.aizynth import AiZynthScorer
from scoring.base import CHEAP, WORKER, Scorer
from scoring.cache import ScoreCache
from scoring.lipinski import LipinskiScorer
from scoring.vina import VinaScorer

import helpers


class CountingScorer(Scorer):
    """Deterministic stand-in that counts how often it really scores."""

    name = "counting"
    failure_value = 1000.0

    def __init__(self, value=0.5):
        self.value = value
        self.calls = 0

    def score(self, state):
        self.calls += 1
        return self.value


def _state(tokens):
    st = G.State.new()
    st.tokens = list(tokens)
    return st


# ---- direction / failure semantics ---------------------------------------

def test_utility_direction():
    assert LipinskiScorer().utility(1.5) == 1.5
    assert VinaScorer("ar").utility(-7.5) == 7.5
    assert AiZynthScorer().utility(0.25) == -0.25


def test_failure_semantics():
    vina, synth, lip = VinaScorer("ar"), AiZynthScorer(), LipinskiScorer()
    assert vina.is_failure(FAILED_DOCKING_SCORE) and not vina.is_failure(-9.0)
    assert synth.is_failure(FAILED_SYNTHESIS_SCORE)
    assert not synth.is_failure(1.0)  # "unsolved" is a legitimate score
    assert vina.is_failure(float("nan")) and vina.is_failure(math.inf)
    assert not lip.is_failure(-2.0)  # invalid SMILES is just a bad score


def test_scorer_flags():
    assert LipinskiScorer().kind == CHEAP and VinaScorer("ar").kind == WORKER
    assert AiZynthScorer().kind == WORKER


def test_scorers_are_picklable():
    for scorer in (LipinskiScorer(0.1, 0.2), VinaScorer("ar", 8), AiZynthScorer()):
        clone = pickle.loads(pickle.dumps(scorer))
        assert clone.name == scorer.name
        assert clone.cache_key_params() == scorer.cache_key_params()


# ---- Lipinski (values are pinned bit-for-bit by the golden file) ------------

def test_lipinski_invalid_smiles():
    scorer = LipinskiScorer()
    assert scorer.score(_state("C(C")) == -2.0       # unbalanced parenthesis
    st = G.State.new()
    st.nesting_cycle_to_close = []
    assert scorer.score(st) == -2.0                    # no open nesting left


def test_lipinski_ratio_terms_change_the_score():
    st = helpers.playout(3, 0.0)
    plain = LipinskiScorer().score(st)
    steered = LipinskiScorer(o_to_c_target=5.0, n_to_c_target=5.0).score(st)
    assert steered < plain


def test_lipinski_no_carbon_skips_ratio_terms():
    # atom_counts() == (0, 1, 0): ratios are undefined, must not divide by zero
    st = _state("N")
    assert LipinskiScorer(0.1, 0.1).score(st) == LipinskiScorer().score(st)


# ---- Vina / AiZynth wrappers (backends monkeypatched) -----------------------

def test_vina_scorer_calls_docking_and_survives_errors(monkeypatch):
    from scoring import vina as docking

    seen = []
    monkeypatch.setattr(docking, "docking_score", lambda protein, smi, depth: seen.append((protein, smi, depth)) or -7.5)
    assert VinaScorer("ar", 12).score(_state("CC")) == -7.5
    assert seen == [("ar", "CC", 12)]

    def boom(*a):
        raise RuntimeError("no vina")

    monkeypatch.setattr(docking, "docking_score", boom)
    assert VinaScorer("ar").score(_state("CC")) == FAILED_DOCKING_SCORE


class _FakeFinder:
    """Stands in for AiZynthFinder: `stats` is what extract_statistics() returns."""

    def __init__(self, stats=None, error=None):
        self.stats, self.error, self.targets = stats, error, []

    def tree_search(self):
        if self.error:
            raise self.error

    def build_routes(self):
        pass

    def extract_statistics(self):
        return self.stats

    @property
    def target_smiles(self):
        return self.targets[-1]

    @target_smiles.setter
    def target_smiles(self, smi):
        self.targets.append(smi)


def test_aizynth_scorer_scores_the_search_statistics_and_survives_errors(monkeypatch):
    from scoring import aizynth
    from scoring.base import UNSOLVED_SYNTHESIS_SCORE

    solved = _FakeFinder({"is_solved": True, "top_score": 0.75})
    monkeypatch.setattr(aizynth, "_finder", solved)
    assert AiZynthScorer().score(_state("CC")) == 0.25
    assert solved.targets == ["CC"]

    monkeypatch.setattr(aizynth, "_finder", _FakeFinder({"is_solved": False}))
    assert AiZynthScorer().score(_state("CC")) == UNSOLVED_SYNTHESIS_SCORE

    monkeypatch.setattr(aizynth, "_finder", _FakeFinder(error=RuntimeError("no aizynth")))
    assert AiZynthScorer().score(_state("CC")) == FAILED_SYNTHESIS_SCORE


def test_aizynth_scorer_does_not_search_a_smiles_rdkit_rejects(monkeypatch, capfd, caplog):
    from scoring import aizynth

    finder = _FakeFinder({"is_solved": True, "top_score": 0.75})
    monkeypatch.setattr(aizynth, "_finder", finder)
    assert AiZynthScorer().score(_state("C1C(N=NC2(SC")) == FAILED_SYNTHESIS_SCORE   # unclosed rings / branch
    assert finder.targets == []                                                       # the finder was not called
    assert "ERROR" not in caplog.text and "Parse Error" not in capfd.readouterr().err  # and nothing is printed


def test_aizynth_module_does_not_need_aizynthfinder_at_import():
    import importlib
    import sys

    # Hide the (stub or real) package: importing the scorer must still work.
    hidden = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith("aizynthfinder")}
    sys.modules["aizynthfinder"] = None  # makes `import aizynthfinder` raise ImportError
    original = sys.modules.pop("scoring.aizynth")  # fresh import, original restored below
    try:
        importlib.import_module("scoring.aizynth")
    finally:
        sys.modules["scoring.aizynth"] = original
        sys.modules["scoring"].aizynth = original  # the import rebinds the package attribute
        sys.modules.pop("aizynthfinder", None)
        sys.modules.update(hidden)


# ---- registry ---------------------------------------------------------------

def test_registry_builds_the_three_scorers():
    ctx = registry.ScorerContext(protein="ar", search_depth=8, o_to_c_target=0.1, n_to_c_target=0.2)
    lip = registry.make_scorer("lipinski", ctx)
    assert isinstance(lip, LipinskiScorer) and lip.cache_key_params() == (0.1, 0.2)
    vina = registry.make_scorer("vina", ctx)
    assert isinstance(vina, VinaScorer) and vina.cache_key_params()[:2] == ("ar", 8)
    assert isinstance(registry.make_scorer("aizynthfinder", ctx), AiZynthScorer)


def test_registry_rejects_unknown_and_protein_less_vina():
    with pytest.raises(ValueError, match="unknown scorer"):
        registry.make_scorer("nope")
    with pytest.raises(ValueError, match="protein"):
        registry.make_scorer("vina")


def test_register_scorer_overrides_and_restores():
    original = registry._FACTORIES["vina"]
    try:
        registry.register_scorer("vina", lambda ctx: CountingScorer(1.0))
        assert isinstance(registry.make_scorer("vina"), CountingScorer)
        registry.register_scorer("extra", lambda ctx: CountingScorer(2.0))
        assert "extra" in registry.scorer_names()
    finally:
        registry.register_scorer("vina", original)
        registry.unregister_scorer("extra")
    assert "extra" not in registry.scorer_names()
    assert isinstance(registry.make_scorer("vina", registry.ScorerContext(protein="ar")), VinaScorer)


# ---- cache ------------------------------------------------------------------

def test_cache_scores_each_smiles_once_and_counts():
    cache, scorer = ScoreCache(), CountingScorer(0.5)
    a, b = _state("CC"), _state("CO")
    assert cache.score(scorer, a) == 0.5
    assert cache.score(scorer, a) == 0.5
    assert cache.score(scorer, b) == 0.5
    assert scorer.calls == 2
    assert cache.stats() == {"hits": 1, "misses": 2, "size": 2}


def test_cache_keys_include_scorer_parameters():
    cache = ScoreCache()
    a, b = CountingScorer(1.0), CountingScorer(2.0)
    a.cache_key_params = lambda: ("x",)
    b.cache_key_params = lambda: ("y",)
    st = _state("CC")
    assert cache.score(a, st) == 1.0
    assert cache.score(b, st) == 2.0


def test_cache_never_stores_failures():
    cache, scorer = ScoreCache(), CountingScorer(1000.0)
    st = _state("CC")
    cache.score(scorer, st)
    cache.score(scorer, st)
    assert scorer.calls == 2 and len(cache) == 0


def test_cache_bypasses_cheap_scorers():
    cache, scorer = ScoreCache(), LipinskiScorer()
    cache.score(scorer, helpers.playout(1, 0.0))
    assert len(cache) == 0 and cache.stats()["misses"] == 0


# ---- score_many -------------------------------------------------------------

class BatchCounter(CountingScorer):
    """A BATCH scorer that counts how many times `score_many` is called and with how many states."""

    batches = None

    def score_many(self, states):
        self.batches = (self.batches or []) + [len(states)]
        return [self.value + i for i, _ in enumerate(states)]


def test_scorer_score_many_defaults_to_a_loop():
    scorer = CountingScorer(0.5)
    assert scorer.score_many([_state("CC"), _state("CO")]) == [0.5, 0.5] and scorer.calls == 2


def test_cache_score_many_sends_the_misses_in_one_batch_and_scores_duplicates_once():
    cache, scorer = ScoreCache(), BatchCounter(10.0)
    first = cache.score_many(scorer, [_state("CC"), _state("CO"), _state("CC")])
    assert scorer.batches == [2]                       # "CC" twice: scored once
    assert first[0] == first[2] and first[0] != first[1]
    again = cache.score_many(scorer, [_state("CO"), _state("CN"), _state("CC")])
    assert scorer.batches == [2, 1]                    # only "CN" is new
    assert again[0] == first[1] and again[2] == first[0]
    assert cache.stats() == {"hits": 3, "misses": 3, "size": 3}  # 1 repeat in batch 1, 2 cached in batch 2


def test_cache_score_many_never_stores_failures_and_skips_cheap_scorers():
    cache = ScoreCache()
    cache.score_many(CountingScorer(1000.0), [_state("CC")])
    assert len(cache) == 0
    cheap_cache = ScoreCache()
    cheap_cache.score_many(LipinskiScorer(), [helpers.playout(1, 0.0)])
    assert len(cheap_cache) == 0 and cheap_cache.stats()["misses"] == 0
