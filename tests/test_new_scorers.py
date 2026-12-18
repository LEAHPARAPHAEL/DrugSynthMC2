"""The scorers `sa_score` and `product`, their config sections, and their use in a search."""

import math
import pickle
import random

import pytest

from game import smiles_gen as G
from scoring import registry
from scoring.base import BATCH, CHEAP, WORKER, Scorer
from scoring.cache import ScoreCache
from scoring.product import FAILED_PRODUCT_SCORE, ProductScorer, unit_factor
from scoring.qed import QedScorer
from scoring.sa import SAScorer
from search import pool
from search.base import make_search
from settings.config import Config, activate

import helpers
from learning.trainer import train

pytest.importorskip("sklearn")


class Smiles:
    """The part of a State the scorers use."""

    def __init__(self, smiles):
        self.smiles = smiles

    def to_smiles(self):
        return self.smiles


class Fixed(Scorer):
    """A scorer that returns a number set by the test."""

    def __init__(self, value, maximize=False, failure_value=None, unit_range=None, kind=CHEAP):
        self.value, self.maximize, self.failure_value = value, maximize, failure_value
        self.unit_range, self.kind = unit_range, kind
        self.name = "fixed"

    def score(self, state):
        return self.value


@pytest.fixture
def trained_config(tmp_path):
    """Builds a Config whose surrogate (rf) is trained on a synthetic signal (molecule size) in a scratch buffer."""
    def make(**kwargs):
        smiles = ["C" * n for n in range(2, 14)] + ["C" * n + "O" for n in range(1, 13)] + ["c1ccccc1" + "C" * n for n in range(8)]
        data = tmp_path / "ligands.csv"
        data.write_text("smiles,pchembl\n" + "\n".join(f"{x},{4 + len(x) / 4}" for x in smiles))
        config = Config(paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models")},
                        surrogate={"kind": "rf", "rf": {"n_estimators": 10}, "min_train": 5, "holdout_fraction": 0.0,
                                   "training_files": [{"path": str(data), "smiles_column": "smiles", "value_column": "pchembl"}]},
                        **kwargs)
        activate(config)
        train(config)
        return config
    return make


# ---------------------------------------------------------------------- base class
def test_is_failure_follows_the_direction():
    low = Fixed(0.0, maximize=False, failure_value=1000.0)
    high = Fixed(0.0, maximize=True, failure_value=-1.0)
    assert low.is_failure(1000.0) and low.is_failure(math.nan) and not low.is_failure(999.0)
    assert high.is_failure(-1.0) and high.is_failure(-5.0) and high.is_failure(math.inf) is True and not high.is_failure(0.0)
    assert not Fixed(0.0, maximize=True).is_failure(-2.0)              # no failure value: Lipinskiness -2.0 is a score


def test_natural_unit_ranges():
    names = {"lipinski": (0.0, 2.0), "aizynthfinder": (1.0, 0.0), "askcos": (1.0, 0.0), "sa_score": (10.0, 1.0)}
    for name, expected in names.items():
        assert registry.make_scorer(name, registry.ScorerContext(protein="ar")).unit_range == expected
    assert registry.make_scorer("vina", registry.ScorerContext(protein="ar")).unit_range is None


# ------------------------------------------------------------------------ SA score
def test_sa_score_ranks_simple_below_complex_and_fails_on_garbage():
    scorer = registry.make_scorer("sa_score")
    assert isinstance(scorer, SAScorer) and scorer.kind == CHEAP and not scorer.maximize
    easy = scorer.score(Smiles("CCO"))
    hard = scorer.score(Smiles("C1CC2CC3CC1CC(C2)C3(C)C(=O)NC4CCC5C4(CCC6C5CCC7=CC(=O)CCC67C)C"))
    assert 1.0 <= easy < hard <= 10.0
    assert abs(easy - 1.0) < 1.0                       # ethanol is about as easy as it gets
    bad = scorer.score(Smiles("not a smiles"))
    assert bad == 1000.0 and scorer.is_failure(bad)


# ------------------------------------------------------------------------ QED
def test_qed_ranks_a_drug_like_molecule_above_a_greasy_chain_and_fails_on_garbage():
    scorer = registry.make_scorer("qed")
    assert isinstance(scorer, QedScorer) and scorer.kind == CHEAP and scorer.maximize and scorer.unit_range == (0.0, 1.0)
    good = scorer.score(Smiles("CC(=O)Nc1ccc(O)cc1"))                       # paracetamol
    poor = scorer.score(Smiles("CCCCCCCCCCCCCCCCCCCCCC"))
    assert 0.0 <= poor < good <= 1.0
    bad = scorer.score(Smiles("not a smiles"))
    assert bad == -1.0 and scorer.is_failure(bad) and not scorer.is_failure(poor)


# ------------------------------------------------------------------------ product
def test_unit_factor():
    assert unit_factor(5, 5, 9) == 0 and unit_factor(9, 5, 9) == 1 and unit_factor(7, 5, 9) == 0.5
    assert unit_factor(4, 5, 9) == 0 and unit_factor(12, 5, 9) == 1          # clipped
    assert unit_factor(3.25, 10, 1) == 0.75 and unit_factor(0, 10, 1) == 1    # lower = better (worst above best)


def test_product_multiplies_the_factors():
    a, b = Fixed(7.0, maximize=True), Fixed(3.25)        # factors 0.5 (worst 5 best 9) and 0.75 (worst 10 best 1)
    product = ProductScorer([(a, 5, 9, 1.0), (b, 10, 1, 1.0)])
    assert product.score(None) == pytest.approx(0.375)
    assert ProductScorer([(a, 5, 9, 2.0), (b, 10, 1, 1.0)]).score(None) == pytest.approx(0.25 * 0.75)
    assert product.maximize and product.utility(0.375) == 0.375
    assert ProductScorer([(Fixed(5.0), 5, 9, 1.0), (b, 10, 1, 1.0)]).score(None) == 0.0     # a factor at its worst
    assert ProductScorer([(Fixed(5.0), 5, 9, 1.0), (b, 10, 1, 1.0)], floor=0.1).score(None) == pytest.approx(0.075)


def test_product_failure_of_one_component_is_a_failure():
    ok = Fixed(2.0, failure_value=1000.0)
    broken = Fixed(1000.0, failure_value=1000.0)
    assert ProductScorer([(ok, 10, 1, 1.0), (broken, 10, 1, 1.0)]).score(None) == FAILED_PRODUCT_SCORE
    product = ProductScorer([(ok, 10, 1, 1.0)])
    assert product.is_failure(FAILED_PRODUCT_SCORE) and not product.is_failure(0.0)
    assert product.utility(FAILED_PRODUCT_SCORE) < product.utility(0.0)


def test_product_flags_and_cache_key():
    cheap, slow, remote = Fixed(1.0), Fixed(1.0, kind=BATCH), Fixed(1.0, kind=WORKER)
    assert ProductScorer([(cheap, 10, 1, 1.0)]).kind == CHEAP
    assert ProductScorer([(cheap, 10, 1, 1.0), (remote, 10, 1, 1.0)]).kind == WORKER
    mixed = ProductScorer([(cheap, 10, 1, 1.0), (slow, 10, 1, 1.0), (remote, 10, 1, 1.0)])
    assert mixed.kind == BATCH                      # one batch component keeps the product in the parent
    mixed = ProductScorer([(cheap, 10, 1, 1.0), (slow, 10, 1, 1.0)])
    assert mixed.cache_key_params() != ProductScorer([(cheap, 10, 1, 1.0), (slow, 10, 1, 2.0)]).cache_key_params()
    assert mixed.cache_key_params() != ProductScorer([(cheap, 10, 1, 1.0), (slow, 10, 2, 1.0)], floor=0.1).cache_key_params()
    assert pickle.loads(pickle.dumps(mixed)).cache_key_params() == mixed.cache_key_params()
    with pytest.raises(ValueError):
        ProductScorer([])


def test_product_built_from_the_config(monkeypatch):
    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: Fixed(0.25, failure_value=1000.0, unit_range=(1.0, 0.0)))
    activate(Config(product={"components": [{"scorer": "aizynthfinder"}, {"scorer": "sa_score", "weight": 2}], "floor": 0.0}))
    product = registry.make_scorer("product", registry.ScorerContext(protein="ar"))
    sa = SAScorer().score(Smiles("CCO"))
    assert product.score(Smiles("CCO")) == pytest.approx(0.75 * unit_factor(sa, 10, 1) ** 2)
    assert "fixed" in repr(product) and "sa_score" in repr(product)


def test_product_needs_a_range_when_the_scorer_has_none():
    activate(Config(product={"components": [{"scorer": "vina"}]}))
    with pytest.raises(ValueError, match="natural range"):
        registry.make_scorer("product", registry.ScorerContext(protein="ar"))
    activate(Config(product={"components": [{"scorer": "vina", "worst": 0, "best": -12}]}))
    assert registry.make_scorer("product", registry.ScorerContext(protein="ar")).components[0][1:3] == (0.0, -12.0)


# ------------------------------------------------------------------------- config
def test_config_validation_of_product():
    good = {"components": [{"scorer": "sa_score"}, {"scorer": "surrogate", "worst": 5, "best": 9, "weight": 0.5}]}
    assert Config(product=good).product.components[1] == {"scorer": "surrogate", "worst": 5, "best": 9, "weight": 0.5}
    for bad in (
        {"components": [{"scorer": "product"}]},                                # no nesting
        {"components": [{"scorer": "nope"}]},
        {"components": [{"scorer": "surrogate", "worst": 5}]},                         # worst without best
        {"components": [{"scorer": "surrogate", "worst": 5, "best": 5}]},
        {"components": [{"scorer": "surrogate", "worst": "a", "best": 9}]},
        {"components": [{"scorer": "sa_score", "weight": 0}]},
        {"components": [{"scorer": "sa_score", "colour": 1}]},                  # unknown key
        {"components": ["sa_score"]},
        {"components": {"scorer": "sa_score"}},
        {"components": [], "floor": 1.0},
    ):
        with pytest.raises(ValueError):
            Config(product=bad)


def test_using_product_without_components_is_an_error():
    with pytest.raises(ValueError, match="product.components"):
        Config(level=2, level_scorers={2: "product"})
    with pytest.raises(ValueError, match="product.components"):
        Config(algorithm="nrpa", scorer="product")
    Config(level=2, level_scorers={2: "product"}, product={"components": [{"scorer": "sa_score"}]})   # fine
    for name in ("surrogate", "sa_score"):
        assert Config(level=2, level_scorers={2: name}).resolved_level_scorers() == ["lipinski", name]


def test_config_describe_fingerprint_and_memory_cap():
    plain = Config(level=2)
    config = Config(level=2, level_scorers={2: "product"}, product={"components": [
        {"scorer": "aizynthfinder"}, {"scorer": "surrogate", "worst": 5, "best": 9}], "floor": 0.05})
    text = config.describe()
    assert "Product scorer: aizynthfinder x surrogate[5->0, 9->1]   floor 0.05" in text and "Surrogate:" in text
    assert config.fingerprint()["product"]["floor"] == 0.05 and "surrogate" in config.fingerprint()
    assert "product" not in plain.fingerprint() and "surrogate" not in plain.fingerprint()
    assert config.uses_aizynthfinder() and not plain.uses_aizynthfinder()      # a factor of the product loads AiZynthFinder
    assert config.used_scorers() == {"lipinski", "aizynthfinder", "surrogate"}
    other = Config(level=2, level_scorers={2: "product"}, product={"components": [{"scorer": "sa_score"}]})
    assert other.fingerprint() != config.fingerprint()


def test_shipped_example_loads():
    config = Config.from_yaml("configs/product_nmcs.yml")
    assert config.resolved_level_scorers() == ["lipinski", "product"]
    assert [c["scorer"] for c in config.product.components] == ["surrogate", "sa_score", "lipinski"]


# ------------------------------------------------------------------- inside a search
@pytest.fixture
def short_uniform_molecules():
    saved = G.State.NGRAMS, G.State.MAX_TOKENS
    G.State.NGRAMS, G.State.MAX_TOKENS = {}, 20
    yield
    G.State.NGRAMS, G.State.MAX_TOKENS = saved


def run_search(config, seed=3):
    activate(config)
    random.seed(seed)
    search = make_search(config, registry.ScorerContext(protein="ar"), "t", ScoreCache())
    return search, search.run(G.State.new())


def test_nmcs_with_a_product_of_sa_score_and_lipinski(short_uniform_molecules):
    config = Config(level=2, level_scorers={1: "lipinski", 2: "product"}, width=3, result="frame-best", heuristic_weight=0.0,
                    product={"components": [{"scorer": "sa_score"}, {"scorer": "lipinski", "weight": 0.5}]})
    search, result = run_search(config)
    assert result.terminal()
    product = search._scorer("product")
    assert product.kind == CHEAP and 0.0 <= product.score(result) <= 1.0
    assert search.scorer_signature()                                  # the product's key (components included) is in it


def test_nmcs_with_a_surrogate_in_pool_workers(trained_config, short_uniform_molecules):
    """The surrogate is a BATCH scorer: the parent scores whole chunks, the workers only play out."""
    config = trained_config(level=2, level_scorers={1: "surrogate", 2: "lipinski"}, width=3, result="frame-best",
                            heuristic_weight=0.0, workers=2)
    try:
        search, result = run_search(config)
        assert result.terminal()
        assert 0 < search._scorer("surrogate").score(result) < 12
    finally:
        pool.close_pool()


def test_product_score_many_calls_a_batch_component_once():
    class Counting(Fixed):
        calls = 0

        def score_many(self, states):
            Counting.calls += 1
            return [self.value] * len(states)

    batch, cheap = Counting(0.5, maximize=True, unit_range=(0.0, 1.0), kind=BATCH), Fixed(2.0, unit_range=(10.0, 1.0))
    product = ProductScorer([(batch, 0.0, 1.0, 1.0), (cheap, 10.0, 1.0, 1.0)])
    out = product.score_many([None, None, None])
    assert Counting.calls == 1 and out == [pytest.approx(0.5 * unit_factor(2.0, 10.0, 1.0))] * 3
