"""evaluation.surrogate_offline: statistics, the prospective split, config, and collect + evaluate with a fake oracle."""

import json
import os

import numpy as np
import pytest

import evaluation.surrogate_offline as offline
from evaluation.surrogate_offline import OfflineConfig
from learning.buffer import Buffer
from settings.config import Config

import helpers

pytest.importorskip("sklearn")


def test_config_file_equals_defaults_and_is_validated(tmp_path):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "surrogate_offline.yml")
    assert OfflineConfig.from_yaml(path) == OfflineConfig()
    (tmp_path / "bad.yml").write_text("nonsense: 1\n")
    with pytest.raises(ValueError, match="unknown key"):
        OfflineConfig.from_yaml(str(tmp_path / "bad.yml"))
    for bad in ({"test_fraction": 1.5}, {"models": ["svm"]}, {"targets": {"x": "up"}}, {"criteria": {"spearman": 0.5}}, {"label_chunk": 0}):
        with pytest.raises(ValueError):
            OfflineConfig(**bad)


def test_statistics():
    rng = np.random.default_rng(0)
    size = rng.integers(10, 40, 400).astype(float)
    signal = rng.normal(size=400)
    y = size + 5 * signal
    assert offline.top_overlap(y, y, 0.1) == 1.0 and offline.top_overlap(y, -y, 0.1) == 0.0
    good = y + rng.normal(size=400)                                       # tracks both size and the signal
    only_size = size + 0.01 * rng.normal(size=400)                        # tracks size only
    assert offline.size_removed_spearman(y, good, size) > 0.8
    assert abs(offline.size_removed_spearman(y, only_size, size)) < 0.15
    assert offline._rho(y, only_size) > 0.5                                # the raw correlation of a size-only predictor looks fine
    assert np.isnan(offline.size_removed_spearman(y[:3], good[:3], size[:3]))


def test_verdict_needs_every_criterion():
    criteria = {"spearman": 0.5, "size_removed_spearman": 0.3, "top_overlap": 0.4, "beat_size_by": 0.1}
    row = {"spearman": 0.6, "size_removed_spearman": 0.35, "top_overlap": 0.45}
    assert offline.verdict(row, {"spearman": 0.4}, criteria)[0]
    ok, checks = offline.verdict(row, {"spearman": 0.55}, criteria)
    assert not ok and [k for k, v in checks.items() if not v] == ["beat_size_by"]
    assert not offline.verdict({**row, "size_removed_spearman": 0.1}, {"spearman": 0.0}, criteria)[0]


def test_split_holds_out_whole_searches_reproducibly():
    groups = ["playout"] * 10 + [f"search{i % 8}" for i in range(40)]
    mask = offline.split(groups, 0.25, seed=3)
    held = {g for g, m in zip(groups, mask) if m}
    assert len(held) == 2 and "playout" not in held
    assert all(m == (g in held) for g, m in zip(groups, mask))           # a search is wholly in or wholly out
    assert (mask == offline.split(groups, 0.25, seed=3)).all()


@pytest.fixture
def small(tmp_path, monkeypatch):
    config = Config(protein="ar", level=2, level_scorers={1: "lipinski", 2: "lipinski"}, width=3, heuristic_weight=0.0,
                    harvest=10, seed=1, game={"max_tokens": 30},
                    paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models")},
                    surrogate={"target": "fake_target", "maximize": True, "rf": {"n_estimators": 10}, "ensemble_size": 2})
    oracle = helpers.FakeOracle()
    monkeypatch.setattr("oracles.registry.make_oracles", lambda protein, cfg: [oracle])
    cfg = OfflineConfig(playouts=80, searches=10, search_workers=2, label_chunk=50, models=["rf"],
                        targets={"fake_target": "higher"}, curve=[20], test_fraction=0.3, seed=0)
    return config, cfg, oracle, tmp_path / "out"


def test_collect_then_evaluate_a_learnable_target(small):
    config, cfg, oracle, out = small
    offline.collect(config, cfg, str(out))
    origin = json.loads((out / "candidates.json").read_text())
    assert sum(1 for i in origin.values() if i["slice"] == "playout") > 20
    assert {i["slice"] for i in origin.values()} - {"playout"} <= {f"search{i}" for i in range(10)}
    buffer = Buffer(config.run_path(config.paths.buffer_dir))
    sources = {r["source"] for r in buffer.rows()}
    buffer.close()
    assert "round0:playout" in sources and any(s.startswith("round0:search") for s in sources)
    labelled = sum(len(c) for c in oracle.calls)
    offline.collect(config, cfg, str(out))                                  # a second start: same candidates, nothing labelled twice
    assert sum(len(c) for c in oracle.calls) == labelled

    result = offline.run_evaluate(config, cfg, str(out))
    entry = result["targets"]["fake_target"]
    assert set(entry["models"]) == {"rf"} and (out / "report.md").exists() and (out / "summary.json").exists()
    rows = entry["models"]["rf"]["tests"]
    assert rows["held-out searches"]["n"] > 0 and rows["held-out playouts"]["n"] > 0
    assert rows["held-out searches"]["spearman"] > 0.7                       # the fake target is heavy atoms: learnable
    assert entry["size_baseline"]["held-out searches"]["spearman"] > 0.99     # and the size baseline gets it exactly
    assert "PASS" in (out / "report.md").read_text() or "FAIL" in (out / "report.md").read_text()
    assert result["data"]["train"] + result["data"]["test held-out searches"] + result["data"]["test held-out playouts"] <= result["data"]["molecules"]


def test_evaluate_refuses_an_almost_empty_buffer(small):
    config, cfg, _, out = small
    with pytest.raises(ValueError, match="run `collect` first"):
        offline.run_evaluate(config, cfg, str(out))
