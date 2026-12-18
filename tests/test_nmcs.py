"""Behaviour of the merged NMCS engine (search.nmcs) beyond the golden master:
per-level scorers, scoring economy, pruning, sampling, failure handling,
result modes, checkpoint / resume, and the worker pool."""

import random

import pytest

from settings.config import Config
from search import nmcs, pool
from search.base import make_search
from game import smiles_gen as G
from scoring import registry
from scoring.cache import ScoreCache

import helpers


@pytest.fixture(autouse=True)
def empty_ngrams_and_short_molecules():
    """Uniform moves, and molecules that finish after 20 tokens (`game.max_tokens`): these tests are about the
    engine, and the cost of an unpruned nested search grows steeply with the molecule size and the number of
    legal moves (60 tokens made some seeds take a minute)."""
    saved = G.State.NGRAMS, G.State.MAX_TOKENS
    G.State.NGRAMS, G.State.MAX_TOKENS = {}, 20
    yield
    G.State.NGRAMS, G.State.MAX_TOKENS = saved


class Recorder(helpers.FakeSynthScorer):
    """Fake synthesis scorer that remembers every SMILES it really scored."""

    def __init__(self, calls):
        self.calls = calls

    def score(self, state):
        smiles = state.to_smiles()
        self.calls.append(smiles)
        return helpers.fake_score(smiles)


@pytest.fixture
def scorers(monkeypatch):
    """Registry with recording fakes; returns {name: [smiles scored]}."""
    calls = {"aizynthfinder": [], "vina": []}

    class RecDock(helpers.FakeDockingScorer):
        def score(self, state):
            calls["vina"].append(state.to_smiles())
            return super().score(state)

    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: Recorder(calls["aizynthfinder"]))
    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: RecDock())
    return calls


def search(job="t", **cfg):
    config = Config(**cfg)
    return make_search(config, registry.ScorerContext(protein="ar"), job, ScoreCache())


def run(job="t", seed=5, **cfg):
    random.seed(seed)
    s = search(job, **cfg)
    return s, s.run(G.State.new())


def trace(job, kind):
    try:
        return [line.split() for line in open(f"result/{job}_{kind}.csv").read().splitlines()]
    except FileNotFoundError:
        return []


def test_every_level_uses_its_own_scorer(scorers):
    # An unpruned level-3 search over random fake scores is huge and its size depends on the random stream
    # (0.5 s to 85 s over seeds 1-5 with the generator of 2026-12-04): the seed is pinned to a cheap one.
    run("lv", seed=1, level=3, level_scorers={1: "vina", 2: "aizynthfinder", 3: "lipinski"}, width=3,
        heuristic_weight=0.0)
    seen = {(int(level), name) for _, level, name, _ in trace("lv", "candidates")}
    assert seen == {(1, "vina"), (2, "aizynthfinder"), (3, "lipinski")}


def test_default_levels_are_all_lipinski(scorers):
    run("dflt", level=1, heuristic_weight=0.0)
    assert {name for _, _, name, _ in trace("dflt", "candidates")} == {"lipinski"}
    assert scorers == {"aizynthfinder": [], "vina": []}          # nothing expensive is ever called


def test_each_smiles_is_scored_once_per_scorer(scorers):
    run("once", level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, heuristic_weight=0.0)
    calls = scorers["aizynthfinder"]
    assert calls and len(calls) == len(set(calls))               # the cache absorbs every repeat


def test_pruning_counters_and_mode(scorers):
    s, _ = run("pr", level=3, level_scorers={1: "aizynthfinder"}, prune_ratio=0.5, width=3,
                 heuristic_weight=0.0)
    assert s.pruner.pruned + s.pruner.spared > 0
    off, _ = run("noprune", level=2, level_scorers={1: "aizynthfinder"}, heuristic_weight=0.0)
    assert off.pruner is None


def test_pruning_with_zero_estimate_playouts_scores_unfinished_states(scorers):
    s, out = run("p0", level=2, level_scorers={1: "aizynthfinder"}, prune_ratio=0.5, prune_playouts=0,
                 heuristic_weight=0.0, result="frame-best")
    assert s.pruner.pruned + s.pruner.spared > 0 and out is not None


def test_width_samples_that_many_candidates(scorers):
    run("w", level=1, level_scorers={1: "aizynthfinder"}, width=2, heuristic_weight=0.0, result="frame-best")
    rows = trace("w", "candidates")
    assert rows and len(rows) % 2 == 0


class _Node:
    """Stand-in for a state: the prior sampler only needs `move_log_priors`."""

    def __init__(self, priors):
        self.priors = priors

    def move_log_priors(self):
        return self.priors


def _frame(priors):
    frame = nmcs.Frame(state=_Node(priors), level=1, best_state=None)
    frame.moves = list(range(len(priors)))
    return frame


def test_prior_sampling_draws_distinct_moves_weighted_by_the_prior(scorers):
    s = search(level=1, level_scorers={1: "aizynthfinder"}, width=3, width_sampling="prior", heuristic_weight=1.0)
    frame = _frame([0.0] * 9 + [8.0])
    random.seed(0)
    picks = [s._prior_order(frame) for _ in range(300)]
    assert all(len(set(p)) == len(p) == 3 for p in picks)
    assert sum(9 in p for p in picks) >= 295                     # weight e^8 against 1: drawn almost every time
    assert {i for p in picks for i in p} == set(range(10))       # the others still appear
    uniform = search(level=1, level_scorers={1: "aizynthfinder"}, width=3, width_sampling="prior", heuristic_weight=0.0)
    picks = [uniform._prior_order(frame) for _ in range(300)]
    assert 40 < sum(9 in p for p in picks) < 160                 # weight 0 = uniform: about 3 of 10


def test_prior_sampling_tries_every_move_of_a_narrow_node(scorers):
    s = search(level=1, level_scorers={1: "aizynthfinder"}, width=8, width_sampling="prior", heuristic_weight=1.0)
    state = random.getstate()
    assert s._prior_order(_frame([0.3, -2.0, 1.0])) == [0, 1, 2]
    assert random.getstate() == state                            # nothing was drawn


def test_prior_sampling_search_is_valid_and_reproducible(scorers):
    cfg = dict(level=2, level_scorers={1: "aizynthfinder"}, width=3, width_sampling="prior", heuristic_weight=1.0,
               result="frame-best")
    (_, a), (_, b) = run("a", **cfg), run("b", **cfg)
    assert a.terminal() and a.to_smiles() == b.to_smiles()


def test_failed_scores_are_never_selected(scorers, monkeypatch):
    class FailsOnNitrogen(helpers.FakeSynthScorer):
        def score(self, state):
            smiles = state.to_smiles()
            return 1000.0 if "N" in smiles else helpers.fake_score(smiles)

    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: FailsOnNitrogen())
    for seed in range(4):
        _, out = run("fail", seed=seed, level=1, level_scorers={1: "aizynthfinder"}, result="frame-best",
                     heuristic_weight=0.0)
        assert "N" not in out.to_smiles()


def test_all_candidates_failing_returns_the_start_state(scorers, monkeypatch):
    class AlwaysFails(helpers.FakeSynthScorer):
        def score(self, state):
            return 1000.0

    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: AlwaysFails())
    _, out = run("allfail", level=1, level_scorers={1: "aizynthfinder"}, result="frame-best")
    assert out.to_smiles() == "C" and not out.terminal()


def test_best_terminal_returns_the_best_seen_anywhere(scorers):
    s, out = run("bt", level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, heuristic_weight=0.0)
    top_values = [float(raw) for _, level, _, raw in trace("bt", "candidates") if level == "2"]
    assert s.best_terminal is not None and s.best_terminal[1] >= max(top_values)
    assert out.to_smiles() == s.best_terminal[0].to_smiles(s.best_terminal[0].tokens)


def test_frame_best_does_not_track_terminals(scorers):
    s, out = run("fb", level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, result="frame-best",
                 heuristic_weight=0.0)
    assert s.best_terminal is None and out.terminal()


def test_tie_break_orders_equal_scores_by_lipinski(scorers, monkeypatch):
    class Flat(helpers.FakeSynthScorer):
        def score(self, state):
            return 0.5                                           # every molecule ties

    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: Flat())
    cfg = dict(level=1, level_scorers={1: "aizynthfinder"}, result="frame-best", heuristic_weight=0.0)
    _, tied = run("tie", tie_break="lipinski", **cfg)
    _, first = run("notie", tie_break="none", **cfg)
    lip = registry.make_scorer("lipinski").score
    assert lip(tied) >= lip(first)


def test_pool_scores_level1_candidates_in_workers(monkeypatch):
    cfg = dict(level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, heuristic_weight=0.0)
    monkeypatch.setattr("settings.config.cpu_count", lambda: 2)
    s, out = run("pool", **cfg)
    try:
        assert out.terminal()
        # the workers (stub AiZynthFinder: every score fails) reported their timings; the parent only
        # scored the few terminal states no worker had seen (it never re-scores a worker's failure)
        assert any(row[0] == "aizynthfinder" for row in trace("pool", "timing"))
        assert s._external and s.cache.misses < len(s._external)
    finally:
        pool.close_pool()


# ---- checkpoint / resume ---------------------------------------------------------

class Killed(Exception):
    pass


LAZY = dict(level=2, level_scorers={1: "aizynthfinder"}, prune_ratio=0.5, prune_playouts=2, tie_break="lipinski",
            result="frame-best")


@pytest.mark.parametrize("cfg", [
    dict(level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}),
    LAZY,
])
def test_resume_gives_the_same_result_as_an_uninterrupted_run(scorers, monkeypatch, cfg):
    _, expected = run("ck_ref", seed=11, **cfg)

    calls = {"n": 0}
    original = nmcs.NMCS._checkpoint_if_needed

    def killer(self, stack):
        calls["n"] += 1
        if calls["n"] == 15:
            self.save_checkpoint(stack)
            raise Killed()
        return original(self, stack)

    monkeypatch.setattr(nmcs.NMCS, "_checkpoint_if_needed", killer)
    random.seed(11)
    first = search("ck_job", **cfg)
    with pytest.raises(Killed):
        first.run(G.State.new())
    assert open(first.checkpoint_path, "rb")

    monkeypatch.setattr(nmcs.NMCS, "_checkpoint_if_needed", original)
    random.seed(999)                                             # the checkpoint restores the real RNG state
    second = search("ck_job", **cfg)
    resumed = second.run(G.State.new())
    assert resumed.to_smiles() == expected.to_smiles()
    import os
    assert not os.path.exists(second.checkpoint_path)            # removed on completion


def test_resume_refuses_a_different_configuration(scorers, monkeypatch):
    original = nmcs.NMCS._checkpoint_if_needed

    def killer(self, stack):
        self.save_checkpoint(stack)
        raise Killed()

    monkeypatch.setattr(nmcs.NMCS, "_checkpoint_if_needed", killer)
    with pytest.raises(Killed):
        search("fp", level=2, level_scorers={1: "aizynthfinder"}).run(G.State.new())
    monkeypatch.setattr(nmcs.NMCS, "_checkpoint_if_needed", original)
    with pytest.raises(RuntimeError, match="different configuration"):
        search("fp", level=2, level_scorers={1: "vina"}).run(G.State.new())
    with pytest.raises(RuntimeError, match="different configuration"):
        search("fp", level=2, level_scorers={1: "aizynthfinder"}, width=3).run(G.State.new())
    # an unchanged configuration (and a different timeout) still resumes
    search("fp", level=2, level_scorers={1: "aizynthfinder"}, timeout=500.0).run(G.State.new())


def test_signal_flag_triggers_a_checkpoint(scorers):
    from search import checkpoint as cu

    class Stop(Exception):
        pass

    s = search("flag", level=2, level_scorers={1: "aizynthfinder"})
    saved = []
    s.save_checkpoint = lambda stack: (saved.append(len(stack)), (_ for _ in ()).throw(Stop()))[0]
    cu.request_checkpoint()
    with pytest.raises(Stop):
        s.run(G.State.new())
    assert saved and not cu.consume_checkpoint_request()          # consumed exactly once


# ------------------------------------------------------------- batch scorers and harvest

class BatchDock(helpers.FakeDockingScorer):
    """BATCH-kind scorer (the default kind) that records the size of every `score_many` call and never scores singly."""

    def __init__(self, batches):
        self.batches = batches

    def score(self, state):
        raise AssertionError("a BATCH scorer must be called through score_many")

    def score_many(self, states):
        self.batches.append(len(states))
        return [-10.0 * helpers.fake_score(s.to_smiles() + "|kd") for s in states]


@pytest.fixture
def batch_dock(monkeypatch):
    batches = []
    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: BatchDock(batches))
    return batches


def test_level1_candidates_are_scored_in_chunks_of_batch_size(batch_dock):
    run("bs", level=1, level_scorers={1: "vina"}, width=7, batch_size=3, heuristic_weight=0.0, result="frame-best")
    assert batch_dock and max(batch_dock) == 3 and 3 in batch_dock
    assert sum(batch_dock) <= 7 * len(batch_dock)


def test_batch_size_does_not_change_the_result(batch_dock):
    outs = {size: run("bsz", seed=3, level=2, level_scorers={1: "vina", 2: "lipinski"}, width=4, batch_size=size,
                      heuristic_weight=0.0)[1].to_smiles() for size in (1, 3, 1000)}
    assert len(set(outs.values())) == 1


def test_batch_estimates_score_the_rollouts_of_a_node_together(batch_dock):
    run("be", level=2, level_scorers={1: "vina"}, prune_ratio=0.5, prune_playouts=2, width=3, batch_size=100,
        heuristic_weight=0.0, result="frame-best")
    assert max(batch_dock) >= 6                      # 3 candidates x 2 estimate playouts in one call


def test_harvest_keeps_the_best_distinct_terminal_molecules(scorers):
    s, _ = run("hv", level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, width=3, harvest=5,
               heuristic_weight=0.0, result="frame-best")
    listed = s.harvest_list()
    assert 1 <= len(listed) <= 5
    assert len({smiles for smiles, _ in listed}) == len(listed)
    assert [u for _, u in listed] == sorted((u for _, u in listed), reverse=True)
    assert all(parse(smiles) for smiles, _ in listed)


def test_harvest_off_by_default_and_does_not_change_the_result(scorers):
    plain, a = run("hv0", seed=2, level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, width=3,
                   heuristic_weight=0.0, result="frame-best")
    kept, b = run("hv1", seed=2, level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, width=3, harvest=4,
                  heuristic_weight=0.0, result="frame-best")
    assert plain.harvest_list() == [] and a.to_smiles() == b.to_smiles()


def parse(smiles):
    from utils.smiles_utils import parse_smiles
    return parse_smiles(smiles) is not None
