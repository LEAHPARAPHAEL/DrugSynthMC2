"""Persistent score cache and the opt-in pool variants (step 4.2-4.4):
--pool-estimates, --parallel-level, --nrpa-batch. Defaults are covered by the golden
master; these tests check the variants with property checks (their random streams
differ from the serial search by design)."""

import glob
import json
import os
import random

import pytest

from settings.config import Config
from search import nmcs, nrpa, pool
from search.base import make_search
from game import smiles_gen as G
from scoring import registry
from scoring.base import CHEAP
from scoring.cache import ScoreCache

import helpers


@pytest.fixture(autouse=True)
def empty_ngrams():
    saved = G.State.NGRAMS
    G.State.NGRAMS = {}
    yield
    G.State.NGRAMS = saved
    pool.close_pool()


class Counting(helpers.FakeSynthScorer):
    """Counts the scores computed in THIS process (workers count their own copies)."""

    def __init__(self):
        self.calls = []

    def score(self, state):
        self.calls.append(state.to_smiles())
        return super().score(state)


def run(config, seed=5, job="v"):
    random.seed(seed)
    search = make_search(config, registry.ScorerContext(protein="ar"), job, ScoreCache())
    return search, search.run(G.State.new())


def trace_lines(job, kind):
    try:
        return open(f"result/{job}_{kind}.csv").read().splitlines()
    except FileNotFoundError:
        return []


# ---- persistent score cache ----------------------------------------------------

class Fixed(helpers.FakeSynthScorer):
    def __init__(self, value=0.5, params=()):
        self.value, self.params, self.calls = value, params, 0

    def score(self, state):
        self.calls += 1
        return self.value

    def cache_key_params(self):
        return self.params


def state_of(tokens):
    st = G.State.new()
    st.tokens = list(tokens)
    return st


def test_persistent_cache_is_shared_between_caches_and_runs(tmp_path):
    d = str(tmp_path / "c")
    a = ScoreCache(d, shard="a")
    scorer = Fixed(0.25, params=("ar", 8))
    assert a.score(scorer, state_of("CCO")) == 0.25 and scorer.calls == 1
    a.close()
    # a later run / another process sees the entry from the start ...
    b = ScoreCache(d, shard="b")
    other = Fixed(0.99, params=("ar", 8))
    assert b.score(other, state_of("CCO")) == 0.25 and other.calls == 0
    assert b.stats() == {"hits": 1, "misses": 0, "size": 1, "loaded": 1}
    # ... and different scorer parameters never read it
    assert b.score(Fixed(0.7, params=("ar", 16)), state_of("CCO")) == 0.7


def test_persistent_cache_picks_up_new_lines_of_other_processes(tmp_path, monkeypatch):
    from scoring import cache as cache_module

    monkeypatch.setattr(cache_module, "REFRESH_SECONDS", 0.0)
    d = str(tmp_path)
    a, b = ScoreCache(d, shard="a"), ScoreCache(d, shard="b")
    scorer = Fixed(0.4)
    a.score(scorer, state_of("CCN"))
    assert b.lookup(scorer, "CCN") == 0.4          # re-read of a's shard on a miss
    # a torn last line is ignored until it is complete
    with open(os.path.join(d, "scores_a.jsonl"), "a") as f:
        f.write('{"scorer": "aizynthfinder", "params": [], "smiles": "CCC", "raw": 0.')
    assert b.lookup(scorer, "CCC") is None
    with open(os.path.join(d, "scores_a.jsonl"), "a") as f:
        f.write('9}\n')
    assert b.lookup(scorer, "CCC") == 0.9


def test_persistent_cache_never_stores_failures_or_cheap_scores(tmp_path):
    d = str(tmp_path)
    cache = ScoreCache(d, shard="a")
    cache.score(Fixed(1000.0), state_of("CCO"))                    # failure
    cheap = Fixed(0.3)
    cheap.kind = CHEAP
    cache.score(cheap, state_of("CCO"))
    cache.close()
    assert glob.glob(os.path.join(d, "*.jsonl")) == [] or all(
        open(f).read() == "" for f in glob.glob(os.path.join(d, "*.jsonl")))


def test_persistent_cache_survives_damaged_lines(tmp_path):
    d = tmp_path
    (d / "scores_x.jsonl").write_text('not json\n{"scorer": "aizynthfinder", "params": [], "smiles": "CC", "raw": 0.5}\n')
    cache = ScoreCache(str(d), shard="y")
    assert cache.lookup(Fixed(), "CC") == 0.5


def test_vina_cache_key_follows_the_box_and_receptor_files(tmp_path, monkeypatch):
    from scoring.vina import VinaScorer

    os.makedirs("data/proteins/zz/zz_structures", exist_ok=True)
    open("data/proteins/zz/zz_box.txt", "w").write("center_x = 0\n")
    open("data/proteins/zz/zz_structures/zz.pdbqt", "w").write("ATOM\n")
    first = VinaScorer("zz", 8).cache_key_params()
    open("data/proteins/zz/zz_box.txt", "w").write("center_x = 5\n")
    assert VinaScorer("zz", 8).cache_key_params() != first         # other binding site -> other key
    assert VinaScorer("zz", 8).cache_key_params()[:2] == ("zz", 8)


def test_pool_workers_write_their_own_cache_shards(tmp_path, monkeypatch):
    monkeypatch.setattr("settings.config.cpu_count", lambda: 2)
    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: helpers.FakeSynthScorer())
    cfg = Config(level=1, level_scorers={1: "aizynthfinder"}, heuristic_weight=0.0, persistent_cache=True)
    d = str(tmp_path / "cache")
    random.seed(2)
    make_search(cfg, registry.ScorerContext(protein="ar"), "pc", ScoreCache(d)).run(G.State.new())
    pool.close_pool()
    shards = glob.glob(os.path.join(d, "scores_*.jsonl"))
    rows = [json.loads(line) for f in shards for line in open(f)]
    assert rows and all(r["scorer"] == "aizynthfinder" for r in rows)
    assert len({os.path.basename(f) for f in shards}) >= 1
    # a fresh cache over the same directory has them all
    assert len(ScoreCache(d, shard="z")) == len({(r["smiles"]) for r in rows})


# ---- config / CLI --------------------------------------------------------------

def test_new_options_validate():
    assert Config(persistent_cache=True).persistent_cache is True and not Config().persistent_cache
    with pytest.raises(ValueError, match="pool_estimates"):
        Config(pool_estimates=True)                              # needs pruning
    Config(pool_estimates=True, prune_ratio=0.5)
    with pytest.raises(ValueError, match="parallel_level"):
        Config(level=3, parallel_level=3)
    assert Config(level=3, parallel_level=2).parallel_level == 2
    with pytest.raises(ValueError, match="nrpa"):
        Config(nrpa_batch=4)
    with pytest.raises(ValueError, match="nmcs"):
        Config(algorithm="nrpa", parallel_level=1)
    with pytest.raises(ValueError):
        Config(algorithm="nrpa", nrpa_batch=0)
    assert Config(algorithm="nrpa").nrpa_batch == 1
    # variants change the algorithm, so they are part of the checkpoint fingerprint; the cache is not
    assert Config(level=3, parallel_level=2).fingerprint() != Config(level=3).fingerprint()
    assert Config(persistent_cache=True).fingerprint() == Config().fingerprint()


def test_yaml_keys_reach_the_config(tmp_path):
    path = tmp_path / "c.yml"
    path.write_text("persistent_cache: true\nlevel: 3\nparallel_level: 2\nprune_ratio: 0.5\npool_estimates: true\n")
    cfg = Config.from_yaml(str(path))
    assert cfg.persistent_cache and cfg.parallel_level == 2 and cfg.pool_estimates
    path.write_text("algorithm: nrpa\nnrpa_batch: 4\n")
    assert Config.from_yaml(str(path)).nrpa_batch == 4


def test_workers_key_validates_and_reaches_the_config(monkeypatch):
    assert Config().workers is None
    with pytest.raises(ValueError, match="workers"):
        Config(workers=0)
    cfg = Config(workers=3)
    assert cfg.pool_size() == 3 and "Workers: 3" in cfg.describe()
    monkeypatch.setattr("settings.config.cpu_count", lambda: 5)
    assert Config().pool_size() == 5                               # not named: the CPU count
    # not a semantic part of the search: a checkpoint resumes under another worker count
    assert Config(workers=3).fingerprint() == Config().fingerprint()


# ---- pool variants ----------------------------------------------------------------

LAZY2 = dict(level=2, level_scorers={1: "aizynthfinder"}, prune_ratio=0.5, prune_playouts=2,
             tie_break="lipinski", result="frame-best", heuristic_weight=0.0, width=3)


@pytest.fixture
def parallel_fakes(monkeypatch):
    made = []

    def make(ctx):
        scorer = Counting()
        made.append(scorer)
        return scorer

    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", make)
    monkeypatch.setattr("settings.config.cpu_count", lambda: 2)
    monkeypatch.setattr("settings.config.cpu_count", lambda: 2)
    return made


def test_pool_estimates_score_the_playouts_in_workers(parallel_fakes):
    cfg = Config(pool_estimates=True, **LAZY2)
    search, out = run(cfg, job="pe")
    assert out.terminal()
    parent_calls = sum(len(s.calls) for s in parallel_fakes)
    assert len(trace_lines("pe", "candidates")) > 3 * parent_calls     # the workers did the scoring
    assert search.pruner.pruned + search.pruner.spared > 0
    _, again = run(cfg, job="pe2")
    assert again.to_smiles() == out.to_smiles()                        # seeded runs are reproducible


def test_without_a_pool_everything_is_scored_in_process(parallel_fakes, monkeypatch):
    monkeypatch.setattr("settings.config.cpu_count", lambda: 1)
    run(Config(**LAZY2), job="serial")
    scored = {s for fake in parallel_fakes for s in fake.calls}
    seen = {line.split()[0] for line in trace_lines("serial", "candidates")}
    assert seen <= scored                                              # everything scored in this process


def test_workers_flag_overrides_the_environment_default(parallel_fakes, monkeypatch):
    monkeypatch.setattr("settings.config.cpu_count", lambda: 2)               # env / CPU default: a pool
    run(Config(workers=1, **LAZY2), job="w1")                    # --workers 1 beats it: serial
    scored = {s for fake in parallel_fakes for s in fake.calls}
    assert {line.split()[0] for line in trace_lines("w1", "candidates")} <= scored
    monkeypatch.setattr("settings.config.cpu_count", lambda: 1)               # default: serial ...
    before = sum(len(f.calls) for f in parallel_fakes)
    run(Config(workers=2, pool_estimates=True, **LAZY2), job="w2")   # ... --workers 2 turns the pool on
    parent_calls = sum(len(f.calls) for f in parallel_fakes) - before
    assert len(trace_lines("w2", "candidates")) > 3 * parent_calls     # the workers did most of the scoring


def test_parallel_level_runs_sub_searches_in_workers(parallel_fakes):
    cfg = Config(level=3, level_scorers={1: "aizynthfinder"}, parallel_level=2, width=2,
                       heuristic_weight=0.0, result="frame-best")
    search, out = run(cfg, job="pl")
    assert out.terminal() and cfg.parallel_level == 2
    assert len(trace_lines("pl", "frames")) > 0                        # workers wrote their traces
    assert sum(len(s.calls) for s in parallel_fakes) < len(trace_lines("pl", "candidates"))
    _, again = run(cfg, job="pl2")
    assert again.to_smiles() == out.to_smiles()


def test_parallel_level_merges_best_terminal_and_pruning(parallel_fakes):
    cfg = Config(level=3, level_scorers={1: "aizynthfinder"}, parallel_level=2, width=2,
                       prune_ratio=0.5, heuristic_weight=0.0)
    search, out = run(cfg, job="pb")
    assert out.terminal()
    assert search.best_terminal is not None and search.best_terminal[0].to_smiles() == out.to_smiles()
    assert search.pruner.pruned + search.pruner.spared > 0


def test_parallel_level_without_a_pool_falls_back_to_serial(monkeypatch, parallel_fakes):
    monkeypatch.setattr("settings.config.cpu_count", lambda: 1)
    cfg = Config(level=3, level_scorers={1: "aizynthfinder"}, parallel_level=2, width=2,
                       heuristic_weight=0.0, result="frame-best")
    _, out = run(cfg, job="pf")
    assert out.terminal()


def test_nrpa_batch_runs_playouts_in_workers(monkeypatch):
    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: helpers.ParallelDockingScorer())
    monkeypatch.setattr("settings.config.cpu_count", lambda: 2)
    cfg = Config(algorithm="nrpa", level=1, nrpa_batch=4, heuristic_weight=0.0)
    search, out = run(cfg, job="nb")
    assert out.terminal()
    assert len(trace_lines("nb", "candidates")) == 100                  # NRPA_ITERATIONS_PER_LEVEL playouts
    assert search.num_mol_count == 101                   # 100 playouts + the level-1 frame itself, as serial
    assert len(search._external) > 0
    _, again = run(cfg, job="nb2")
    assert again.to_smiles() == out.to_smiles()


def test_nrpa_batch_needs_a_worker_kind_scorer(monkeypatch):
    monkeypatch.setattr("settings.config.cpu_count", lambda: 2)
    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: helpers.FakeDockingScorer())  # BATCH kind, not WORKER
    search = make_search(Config(algorithm="nrpa", level=1, nrpa_batch=4),
                         registry.ScorerContext(protein="ar"), "nb3", ScoreCache())
    assert search.batch == 1


def test_pool_with_a_worker_scorer_and_a_batch_scorer_together(parallel_fakes, monkeypatch):
    """Level 1 is scored by a WORKER scorer in the pool while the best-terminal secondary scorer is BATCH: the parent
    scores the latter in batches, the workers never see it."""
    batches = []

    class Batch(helpers.FakeDockingScorer):
        def score(self, state):
            raise AssertionError("BATCH scorers are called through score_many")

        def score_many(self, states):
            batches.append(len(states))
            return [-10.0 * helpers.fake_score(s.to_smiles()) for s in states]

    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: Batch())
    cfg = Config(level=1, level_scorers={1: "aizynthfinder"}, best_secondary_scorer="vina", width=4, heuristic_weight=0.0)
    _, out = run(cfg, job="mixed")
    assert out.terminal() and batches and max(batches) > 1
    assert sum(len(f.calls) for f in parallel_fakes) < len(trace_lines("mixed", "candidates"))   # workers scored the rest
