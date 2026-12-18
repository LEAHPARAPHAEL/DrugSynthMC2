"""GNRPA (search.gnrpa, search.policy): the policy arithmetic, the engine (budget, batching, harvest, failures, checkpoint,
pool), the configuration, and the code keys of both generators."""

import math
import os
import random

import pytest

from game import smiles_gen as G
from scoring import registry
from scoring.cache import ScoreCache
from search import gnrpa, pool
from search.base import make_search
from search.policy import Policy, adapt, sample_playout, softmax
from settings.config import Config, GnrpaConfig

import helpers


@pytest.fixture(autouse=True)
def empty_ngrams_and_short_molecules():
    saved = G.State.NGRAMS, G.State.MAX_TOKENS
    G.State.NGRAMS, G.State.MAX_TOKENS = {}, 20
    yield
    G.State.NGRAMS, G.State.MAX_TOKENS = saved


@pytest.fixture
def fakes(monkeypatch):
    """`vina` = a deterministic BATCH-kind scorer (lower is better) that records its batch sizes."""
    batches = []

    class Docking(helpers.FakeDockingScorer):
        def score_many(self, states):
            batches.append(len(states))
            return [self.score(s) for s in states]

    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: Docking())
    return batches


def config(**gnrpa):
    gnrpa = {"scorer": "vina", "iterations": 4, **gnrpa}
    return Config(algorithm="gnrpa", level=2, heuristic_weight=0.0, gnrpa=gnrpa, harvest=5)


def search(cfg, job="g"):
    return make_search(cfg, registry.ScorerContext(protein="ar"), job, ScoreCache())


def run(cfg, seed=3, job="g"):
    random.seed(seed)
    s = search(cfg, job)
    return s, s.run(G.State.new())


# ------------------------------------------------------------------ the policy arithmetic

def codes(*names):
    return [((n,), (n, "ctx"), (n, "ctx", "full"), (n, "shape")) for n in names]


def cfg_of(**kw):
    return GnrpaConfig(**{"clip": None, "epsilon": 0.0, **kw})


def test_adapt_raises_the_chosen_move_and_lowers_the_others_in_proportion_to_their_probability():
    policy = Policy()
    steps = [(codes("a", "b", "c"), [0.0, math.log(2.0), 0.0], 0)]          # p = (1/4, 1/2, 1/4)
    new = adapt(policy, steps, cfg_of(alpha=1.0, rates={"global": 0.2, "coarse": 0.3, "full": 0.5, "shape": 0.1}))
    for table, rate in zip(new.w, (0.2, 0.3, 0.5, 0.1)):
        values = {k[0]: v for k, v in table.items()}
        assert values["a"] == pytest.approx(rate * 0.75)
        assert values["b"] == pytest.approx(-rate * 0.5)
        assert values["c"] == pytest.approx(-rate * 0.25)
        assert sum(values.values()) == pytest.approx(0.0)                  # the gradient sums to zero
    assert len(policy) == 0                                                # the old policy is untouched


def test_adapt_uses_the_probabilities_of_the_old_policy_for_every_step():
    steps = [(codes("a", "b"), [0.0, 0.0], 0)]
    once = adapt(Policy(), steps, cfg_of())
    twice = adapt(Policy(), steps * 2, cfg_of())
    for t in range(4):
        for key, value in once.w[t].items():
            assert twice.w[t][key] == pytest.approx(2 * value)


def test_adapt_makes_the_played_sequence_more_probable():
    """Gradient ascent on log p(sequence): small steps on a real playout of the token game never lower it."""
    random.seed(5)
    cfg = cfg_of(alpha=0.1)
    policy = Policy()
    for _ in range(4):
        steps, _ = sample_playout(G.State.new(), policy, cfg, 0.0, random)
        before = sum(math.log(softmax([b + s for b, s in zip(beta, policy.shifts(c))])[i]) for c, beta, i in steps if len(c) > 1)
        new = adapt(policy, steps, cfg)
        after = sum(math.log(softmax([b + s for b, s in zip(beta, new.shifts(c))])[i]) for c, beta, i in steps if len(c) > 1)
        assert after > before
        policy = new


def test_clip_decay_and_forced_moves():
    steps = [(codes("a", "b"), [0.0, 0.0], 0), (codes("only"), [0.0], 0)]
    big = adapt(Policy(), steps * 50, GnrpaConfig(alpha=5.0, clip=1.0, epsilon=0.0))
    assert max(abs(v) for table in big.w for v in table.values()) == pytest.approx(1.0)
    assert all(k[0] != "only" for table in big.w for k in table)           # a forced move has no gradient
    shrunk = adapt(Policy(({("g",): 1.0}, {}, {})), [], cfg_of(decay=0.25))
    assert shrunk.w[0][("g",)] == pytest.approx(0.75)


def test_sampling_follows_the_prior_and_the_epsilon_floor_keeps_exploring():
    class Fake:
        """One decision between three moves, then terminal."""
        done = False

        def terminal(self):
            return self.done

        def legal_moves(self):
            return ["x", "y", "z"]

        def policy_codes(self, moves):
            return codes("x", "y", "z")

        def move_log_priors(self):
            return [math.log(0.5), math.log(0.3), math.log(0.2)]

        def play(self, move):
            self.done = True

    def frequencies(policy, cfg, n=6000):
        rng, counts = random.Random(1), [0, 0, 0]
        for _ in range(n):
            steps, _ = sample_playout(Fake(), policy, cfg, 1.0, rng)
            counts[steps[0][2]] += 1
        return [c / n for c in counts]

    assert frequencies(Policy(), cfg_of()) == pytest.approx([0.5, 0.3, 0.2], abs=0.03)    # empty policy = the prior
    pushed = Policy(({("z",): 6.0}, {}, {}))                                            # z strongly favoured
    assert frequencies(pushed, cfg_of(epsilon=0.0))[2] > 0.95
    floor = frequencies(pushed, cfg_of(epsilon=0.2))
    assert floor[0] == pytest.approx(0.2 * 0.5, abs=0.02) and floor[1] == pytest.approx(0.2 * 0.3, abs=0.02)


# ------------------------------------------------------------------ the engine

def test_a_search_counts_its_playouts_and_adaptations(fakes):
    s, out = run(config(iterations=4))
    assert out.terminal()
    summary = s.summary()
    assert summary["playouts"] == 16                                      # N ** level
    assert summary["adaptations"] == 4 * 4 + 4                            # every iteration of 5 frames adapts
    assert 0.0 < summary["mean_entropy"]
    _, level1 = run(Config(algorithm="gnrpa", level=1, gnrpa={"scorer": "vina", "iterations": 7}))
    assert level1.terminal()
    s3, _ = run(Config(algorithm="gnrpa", level=3, gnrpa={"scorer": "vina", "iterations": 3}))
    assert s3.summary()["playouts"] == 27


def test_adapt_on_improvement_adapts_less_than_always(fakes):
    always, _ = run(config(adapt="always"))
    improvement, _ = run(config(adapt="improvement"))
    assert improvement.summary()["adaptations"] < always.summary()["adaptations"]
    assert improvement.summary()["adaptations"] <= improvement.summary()["improvements"]


def test_the_playout_budget_ends_the_search(fakes):
    s, out = run(Config(algorithm="gnrpa", level=3, gnrpa={"scorer": "vina", "iterations": 5, "max_playouts": 30}))
    assert s.summary()["playouts"] == 30 and out.terminal()


def test_a_timeout_returns_a_plain_playout(fakes):
    s, out = run(Config(algorithm="gnrpa", level=2, timeout=1e-9, gnrpa={"scorer": "vina", "iterations": 4}))
    assert s.summary()["playouts"] == 0 and out.terminal()


def test_the_result_is_the_best_molecule_seen_and_a_run_is_reproducible(fakes):
    s, out = run(config(iterations=5), seed=7, job="a")
    best = s.harvest_list()[0]
    assert out.to_smiles() == best[0]                                      # lower docking = better: utility is the negative
    _, again = run(config(iterations=5), seed=7, job="b")
    assert again.to_smiles() == out.to_smiles()
    _, other = run(config(iterations=5), seed=8, job="c")
    assert other.terminal()


def test_harvest_is_distinct_sorted_and_bounded(fakes):
    s, _ = run(config(iterations=6))
    harvest = s.harvest_list()
    assert 1 < len(harvest) <= 5
    assert len({smiles for smiles, _ in harvest}) == len(harvest)
    assert [u for _, u in harvest] == sorted((u for _, u in harvest), reverse=True)


def test_a_failed_score_is_never_selected(monkeypatch):
    class Sometimes(helpers.FakeDockingScorer):
        def score(self, state):
            return 1000.0 if int(helpers.fake_score(state.to_smiles()) * 1000) % 2 else super().score(state)

    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: Sometimes())
    s, out = run(config(iterations=5))
    assert s.summary()["failures"] > 0
    assert Sometimes().score(out) < 1000.0
    assert s.harvest_list() and all(u > -1000.0 for _, u in s.harvest_list())      # failures stay out of the harvest


def test_a_batch_scorer_scores_whole_batches(fakes):
    run(Config(algorithm="gnrpa", level=1, heuristic_weight=0.0, gnrpa={"scorer": "vina", "iterations": 8, "batch": 4}))
    assert max(fakes) > 1 and len(fakes) <= 3                              # batches of up to 4, not 8 single calls
    fakes.clear()
    run(Config(algorithm="gnrpa", level=1, heuristic_weight=0.0, gnrpa={"scorer": "vina", "iterations": 8, "batch": 1}))
    assert set(fakes) == {1}


def test_workers_play_and_score_the_playouts(monkeypatch):
    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: helpers.ParallelDockingScorer())
    cfg = Config(algorithm="gnrpa", level=1, heuristic_weight=0.0, workers=2, gnrpa={"scorer": "vina", "iterations": 6, "batch": 3})
    try:
        s, out = run(cfg)
    finally:
        pool.close_pool()
    assert out.terminal() and s.summary()["playouts"] == 6
    assert len(s._external) > 0                                            # the workers' scores, never re-scored here


class Killed(Exception):
    pass


def test_resume_gives_the_same_result_as_an_uninterrupted_run(fakes, monkeypatch):
    cfg = config(iterations=5)
    _, expected = run(cfg, seed=11, job="ref")
    calls = {"n": 0}
    original = gnrpa.GNRPA._checkpoint_if_needed

    def killer(self, stack):
        calls["n"] += 1
        if calls["n"] == 15:
            self.save_checkpoint(stack)
            raise Killed()
        return original(self, stack)

    monkeypatch.setattr(gnrpa.GNRPA, "_checkpoint_if_needed", killer)
    random.seed(11)
    first = search(cfg, "ck")
    with pytest.raises(Killed):
        first.run(G.State.new())
    monkeypatch.setattr(gnrpa.GNRPA, "_checkpoint_if_needed", original)
    random.seed(999)                                                       # the checkpoint restores the random state
    second = search(cfg, "ck")
    assert second.run(G.State.new()).to_smiles() == expected.to_smiles()
    assert not os.path.exists(second.checkpoint_path)
    assert second.summary()["playouts"] == 25


def test_resume_refuses_another_policy_setting(fakes, monkeypatch):
    original = gnrpa.GNRPA._checkpoint_if_needed

    def killer(self, stack):
        self.save_checkpoint(stack)
        raise Killed()

    monkeypatch.setattr(gnrpa.GNRPA, "_checkpoint_if_needed", killer)
    with pytest.raises(Killed):
        search(config(alpha=1.0), "fp").run(G.State.new())
    monkeypatch.setattr(gnrpa.GNRPA, "_checkpoint_if_needed", original)
    with pytest.raises(RuntimeError, match="different configuration"):
        search(config(alpha=0.5), "fp").run(G.State.new())


# ------------------------------------------------------------------ the keys of the two generators

def test_the_token_game_gives_four_keys_per_move():
    state = G.State.new()
    moves = state.legal_moves()
    keys = state.policy_codes(moves)
    assert len(keys) == len(moves)
    assert all(len(k) == 4 for k in keys) and all(hash(part) is not None for k in keys for part in k)
    assert len({k[0] for k in keys}) == len({m.move_type for m in moves})   # the global key is the move type


# ------------------------------------------------------------------ the configuration

def test_gnrpa_config_validation_and_defaults():
    c = Config(algorithm="gnrpa")
    assert c.gnrpa.scorer == "lipinski" and c.gnrpa.rates == {"global": 0.2, "coarse": 0.3, "full": 0.5, "shape": 0.0} and c.harvest == 0
    assert c.named_scorers() == {"lipinski"} and "Policy:" in c.describe()
    assert Config(algorithm="gnrpa", gnrpa={"rates": {"full": 1.0}}).gnrpa.rates["global"] == 0.2     # merged with the defaults
    for bad in ({"rates": {"top": 1.0}}, {"rates": {"global": 0, "coarse": 0, "full": 0, "shape": 0}}, {"iterations": 0}, {"alpha": 0},
                {"clip": 0}, {"decay": 1.0}, {"epsilon": 1.0}, {"adapt": "never"}, {"scorer": "nonsense"}, {"batch": 0}):
        with pytest.raises(ValueError):
            GnrpaConfig(**bad)
    with pytest.raises(ValueError, match="gnrpa"):
        Config(algorithm="gnrpa", width=4)                                  # an NMCS key
    with pytest.raises(ValueError, match="gnrpa"):
        Config(algorithm="gnrpa", nrpa_batch=2)
    assert Config(algorithm="gnrpa", harvest=10).harvest == 10
    with pytest.raises(ValueError):
        Config(algorithm="gnrpa", harvest=-1)


def test_the_policy_settings_are_part_of_the_checkpoint_fingerprint():
    base = Config(algorithm="gnrpa").fingerprint()
    assert Config(algorithm="gnrpa", gnrpa={"alpha": 0.5}).fingerprint() != base
    assert Config(algorithm="gnrpa", harvest=3).fingerprint() != base
    assert Config(algorithm="gnrpa", timeout=9.0).fingerprint() == base


def test_gnrpa_with_a_product_scorer_names_its_components():
    c = Config(algorithm="gnrpa", gnrpa={"scorer": "product"}, product={"components": [{"scorer": "sa_score"}, {"scorer": "lipinski"}]})
    assert c.used_scorers() == {"sa_score", "lipinski"}
    with pytest.raises(ValueError, match="components"):
        Config(algorithm="gnrpa", gnrpa={"scorer": "product"})


def test_a_policy_stored_with_three_tables_is_padded_and_adapts():
    old = Policy(({("a",): 0.5}, {("a", "ctx"): 0.1}, {("a", "ctx", "full"): 0.2}))
    assert len(old.w) == 4 and old.w[3] == {} and old.shifts(codes("a")) == [pytest.approx(0.8)]
    legacy = Policy()
    legacy.w = legacy.w[:3]                                      # what unpickling a version stored before the shape table gives
    padded = Policy(legacy.w)
    steps = [(codes("a", "b"), [0.0, 0.0], 0)]
    new = adapt(padded, steps, cfg_of())
    assert len(new.w) == 4 and not new.w[3] and new.w[0]                           # shape rate 0 by default: that table is not touched
    assert adapt(padded, steps, cfg_of(rates={"shape": 0.5})).w[3]
