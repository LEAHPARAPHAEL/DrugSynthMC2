"""The size baseline of a surrogate target (`surrogate.baseline: size`): learning/baseline.py, the trainer, the scorer, the campaign's rho."""

import types

import numpy as np
import pytest

pytest.importorskip("sklearn")

from campaign.driver import Campaign
from learning.baseline import SizeBaseline, heavy_atoms, reference_rows
from learning.buffer import Buffer
from learning.store import ModelStore
from learning.trainer import train
from scoring.surrogate import SurrogateScorer
from settings.config import Config, activate


def test_the_baseline_is_the_mean_at_that_size_and_continues_beyond_with_the_slope():
    sizes = np.repeat(np.arange(10, 21), 4)
    baseline = SizeBaseline.fit(sizes, 2.0 * sizes + 1.0, window=1, min_count=8)
    assert baseline([15]) == pytest.approx([31])
    assert baseline([10, 20]) == pytest.approx([22, 40])                  # a window at the edge of the data sees only one side
    assert baseline([25, 5]) == pytest.approx([40 + 2 * 5, 22 - 2 * 5])   # the slope of the fit beyond the covered sizes
    again = SizeBaseline.from_json(baseline.to_json())
    assert again([12, 30]) == pytest.approx(baseline([12, 30]), abs=1e-3)


def test_the_window_widens_until_it_holds_enough_molecules():
    sizes = np.array([10] * 3 + [20] * 3)
    values = np.array([1.0] * 3 + [5.0] * 3)
    baseline = SizeBaseline.fit(sizes, values, window=0, min_count=6)      # one window around any size holds all six
    assert baseline([10, 20]) == pytest.approx([3.0, 3.0])
    with pytest.raises(ValueError, match="reference molecules"):
        SizeBaseline.fit(sizes, values, min_count=10)


def test_heavy_atoms_and_the_reference_rows():
    assert list(heavy_atoms(["CCO", "c1ccccc1"])) == [3, 6]
    rows = [{"source": "round0:bootstrap"}] * 3 + [{"source": "round1:top"}] * 2
    assert len(reference_rows(rows, 3)) == 3 and len(reference_rows(rows, 4)) == 5      # too few round-0 rows: every row


def test_baseline_config_validation():
    for bad in ({"baseline": "length"}, {"baseline_min": 1}, {"baseline_window": -1}):
        with pytest.raises(ValueError):
            Config(surrogate={"target": "pchembl", **bad})


def config_in(tmp_path, **surrogate):
    base = {"kind": "rf", "rf": {"n_estimators": 30}, "min_train": 5, "holdout_fraction": 0.1, "baseline_min": 5}
    base.update(surrogate)
    return Config(paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models")}, surrogate=base)


def two_population_buffer(config):
    """Prior playouts: score = heavy atoms. Later molecules (an oxygen at the end): 5 above the prior at their size."""
    buffer = Buffer(config.paths.buffer_dir)
    for n in range(2, 22):
        buffer.add("C" * n, {"pchembl": float(n)}, round=0, source="round0:bootstrap")
        buffer.add("C" * n + "O", {"pchembl": n + 1 + 5.0}, round=1, source="round1:top")
    return buffer


def test_the_model_learns_the_score_above_the_baseline(tmp_path):
    config = config_in(tmp_path, baseline="size")
    buffer = two_population_buffer(config)
    version, meta = train(config, buffer)
    assert meta["baseline"]["slope"] == pytest.approx(1.0, abs=0.05)
    activate(config)
    mean, _, valid = SurrogateScorer("ar").predict(["C" * 12, "C" * 12 + "O"])
    assert valid.all() and mean[1] - mean[0] > 3.0                         # the later population is about 5 above the prior
    assert abs(mean[0]) < 3.0                                              # the prior's molecule is about 0, not about 12
    plain = config_in(tmp_path / "plain")
    train(plain, two_population_buffer(plain))
    assert train(plain, two_population_buffer(plain))[1]["baseline"] is None


def test_a_model_and_a_configuration_that_disagree_about_the_baseline_are_refused(tmp_path):
    trained = config_in(tmp_path, baseline="size")
    train(trained, two_population_buffer(trained))
    activate(config_in(tmp_path, baseline="none"))
    with pytest.raises(ValueError, match="size baseline"):
        SurrogateScorer("ar")
    activate(trained)
    SurrogateScorer("ar")


def test_the_campaign_compares_predictions_with_labels_on_the_models_scale(tmp_path):
    config = config_in(tmp_path, baseline="size")
    train(config, two_population_buffer(config))
    stub = types.SimpleNamespace(store=ModelStore(config.paths.model_dir))
    members = ["C" * 6, "C" * 10]
    labels = {"C" * 6: 6.0, "C" * 10: 15.0}
    scale = Campaign._as_predicted(stub, members, labels, {s: {"version": 1} for s in members})
    assert scale == pytest.approx([0.0, 5.0], abs=0.3)                     # minus the prior's score at that size
    plain = types.SimpleNamespace(store=types.SimpleNamespace(meta=lambda version: {}))
    assert Campaign._as_predicted(plain, members, labels, {s: {"version": 1} for s in members}) == pytest.approx([6.0, 15.0])
