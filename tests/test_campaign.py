"""The active-learning campaign: acquisition, generation, labelling, the driver (rounds, resume), config."""

import json
import os

import numpy as np
import pytest
from rdkit import Chem

import campaign.driver as driver
from campaign.driver import Campaign
from campaign.generate import random_playouts, search_config, task_seed
from campaign.label import label_molecules
from learning.acquisition import select
from learning.buffer import Buffer
from oracles.base import OracleError
from oracles.sa import SaOracle
from search.base import setup_process
from settings.config import Config

import helpers

pytest.importorskip("sklearn")


# ---------------------------------------------------------------------------------------- acquisition
def test_select_takes_top_then_uncertain_then_random_without_overlap():
    utility = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0])
    std = np.array([0.0, 0.0, 0.1, 9.0, 8.0, 0.2, 0.3, 0.4])
    chosen = select(utility, std, {"top": 2, "uncertain": 2, "random": 2}, np.random.default_rng(0))
    assert chosen["top"] == [0, 1] and chosen["uncertain"] == [3, 4] and len(chosen["random"]) == 2
    everything = sum(chosen.values(), [])
    assert len(set(everything)) == 6 and not set(chosen["random"]) & {0, 1, 3, 4}
    again = select(utility, std, {"top": 2, "uncertain": 2, "random": 2}, np.random.default_rng(0))
    assert again == chosen                                              # seeded: reproducible


def test_select_shrinks_when_few_molecules_are_left():
    chosen = select([1.0, 2.0, 3.0], [0.1, 0.2, 0.3], {"top": 2, "uncertain": 2, "random": 5}, np.random.default_rng(0))
    assert chosen == {"top": [2, 1], "uncertain": [0], "random": []}
    assert select([], [], {"top": 1}, np.random.default_rng(0)) == {"top": [], "uncertain": [], "random": []}


# ------------------------------------------------------------------------------------------ generation
def test_seeds_and_search_config():
    assert task_seed(None, 1, 2) is None and task_seed(3, 1, 2) == task_seed(3, 1, 2)
    assert len({task_seed(3, r, i) for r in range(3) for i in range(5)}) == 15
    config = Config(workers=4, checkpoint=True)
    assert search_config(config).workers == 1 and search_config(config).checkpoint is False and config.workers == 4


def test_random_playouts_are_distinct_valid_and_seeded():
    config = Config(seed=5, heuristic_weight=0.0, game={"max_tokens": 14})
    setup_process(config)
    found, sequences = random_playouts(config, 15)
    assert sequences == {}                           # only recorded with policy.use
    assert len(found) == len(set(found)) == 15 and all(Chem.MolFromSmiles(s) for s in found)
    assert random_playouts(config, 15)[0] == found


# --------------------------------------------------------------------------------------------- labelling
def test_label_molecules_skips_labelled_and_counts_failures(tmp_path):
    buffer = Buffer(str(tmp_path))
    oracle = helpers.FakeOracle(fail=["CCN"])
    stats = label_molecules([oracle], buffer, ["CCO", "CCN", "CCC"], 2, {"CCO": {"slice": "top", "pred_mean": 1.0}})
    assert stats == {"fake": {"labelled": 2, "failed": 1}} and len(buffer) == 2
    row = next(r for r in buffer.rows() if r["smiles"] == "CCO")
    assert row["source"] == "round2:top" and row["meta"]["pred_mean"] == 1.0 and row["round"] == 2
    label_molecules([oracle], buffer, ["CCO", "CCC"], 3, {})
    assert oracle.calls[1:] == []                                       # both already labelled: no call


def test_a_chunked_oracle_writes_the_buffer_after_every_chunk(tmp_path):
    """A slow oracle (`chunk`, Boltz-2) is called per chunk and its rows reach the buffer before the next call: a stopped run keeps them."""
    class Chunked(helpers.FakeOracle):
        chunk = 2

        def label(self, smiles):
            self.in_buffer = [len(buffer)] if "in_buffer" not in self.__dict__ else self.in_buffer + [len(buffer)]
            return super().label(smiles)

    buffer = Buffer(str(tmp_path))
    oracle = Chunked()
    stats = label_molecules([oracle], buffer, ["CCO", "CCN", "CCC", "CCCC", "CCCCC"], 1, {})
    assert [len(c) for c in oracle.calls] == [2, 2, 1] and oracle.in_buffer == [0, 2, 4]
    assert stats == {"fake": {"labelled": 5, "failed": 0}}


# ------------------------------------------------------------------------------------------------ driver
@pytest.fixture
def make_config(tmp_path):
    def make(**changes):
        base = dict(protein="ar", level=2, level_scorers={1: "surrogate", 2: "lipinski"}, width=3, heuristic_weight=0.0,
                    harvest=4, seed=1, game={"max_tokens": 14},
                    paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models")},
                    surrogate={"target": "fake_target", "maximize": True, "kind": "rf", "rf": {"n_estimators": 10}, "min_train": 5,
                               "holdout_fraction": 0.2},
                    campaign={"rounds": 2, "molecules_per_round": 4, "generation_workers": 2, "bootstrap_molecules": 40,
                              "label_per_round": {"top": 3, "uncertain": 2, "random": 2}, "state_dir": str(tmp_path / "state")})
        base.update(changes)
        config = Config(**base)
        setup_process(config)
        return config
    return make


def test_a_campaign_runs_rounds_trains_versions_and_reports(make_config, tmp_path):
    config = make_config()
    oracle = helpers.FakeOracle()
    rows = Campaign(config, [oracle, SaOracle()]).run()
    assert [r["round"] for r in rows] == [0, 1, 2] and [r["kind"] for r in rows] == ["bootstrap", "search", "search"]
    assert [r["version_trained"] for r in rows] == [1, 2, 3] and [r["model_used"] for r in rows] == [None, 1, 2]
    assert rows[0]["labelled"] == rows[0]["candidates"] <= 40
    for row in rows[1:]:
        assert 0 < row["selected"] <= 7 and row["labelled"] <= row["selected"] and "oracle_best" in row
        assert row["searches"] == 4 and row["buffer_size"] > rows[0]["buffer_size"]
    assert rows[1]["buffer_size"] < rows[2]["buffer_size"]
    state = tmp_path / "state"
    assert (state / "round_001" / "candidates.json").exists() and (state / "round_001" / "selected.json").exists()
    assert "Campaign report" in (state / "report.md").read_text() and len((state / "rounds.jsonl").read_text().splitlines()) == 3
    selected = json.loads((state / "round_001" / "selected.json").read_text())
    assert {i["slice"] for i in selected.values()} <= {"top", "uncertain", "random"}
    assert all(i["version"] == 1 for i in selected.values())
    buffer = Buffer(str(tmp_path / "buf"))
    assert all("sa_score" in r["values"] for r in buffer.rows())         # the second oracle labelled everything too
    assert any(r["source"].startswith("round2:") for r in buffer.rows())


def test_a_dead_worker_does_not_hang_the_round(make_config):
    from campaign import generate
    config = make_config()
    results, stats = generate._run_pool(config, 1, 4, 2, run_task=helpers.die_once, patience=6)
    assert [r["index"] for r in results] == [0, 1, 2, 3] and all(r["result"] == "CCO" for r in results)
    assert stats["pool_restarts"] == 1 and stats["searches_failed"] == 0
    assert stats["searches_cut"] == 0 and stats["search_seconds_max"] == 0.1


def test_a_finished_campaign_can_be_extended_and_resumes_without_repeating(make_config):
    first = helpers.FakeOracle()
    Campaign(make_config(), [first]).run()
    config = make_config(campaign={**Config().campaign.__dict__, "rounds": 3, "molecules_per_round": 4, "generation_workers": 2,
                                   "bootstrap_molecules": 40, "label_per_round": {"top": 3, "uncertain": 2, "random": 2},
                                   "state_dir": make_config().campaign.state_dir})
    second = helpers.FakeOracle()
    rows = Campaign(config, [second]).run()
    assert [r["round"] for r in rows] == [0, 1, 2, 3] and len(second.calls) == 1        # only round 3 was labelled
    assert not set(second.calls[0]) & {s for call in first.calls for s in call}          # nothing labelled twice


def test_an_interrupted_label_stage_resumes_without_generating_again(make_config, monkeypatch):
    config = make_config(campaign={"rounds": 1, "molecules_per_round": 4, "generation_workers": 2, "bootstrap_molecules": 40,
                                   "label_per_round": {"top": 3, "uncertain": 2, "random": 2},
                                   "state_dir": make_config().campaign.state_dir})
    with pytest.raises(OracleError):
        Campaign(config, [helpers.FakeOracle(explode=True)]).run()
    state = json.loads(open(os.path.join(config.campaign.state_dir, "state.json")).read())
    assert (state["round"], state["stage"]) == (0, "label")
    generated = []
    monkeypatch.setattr(driver, "random_playouts", lambda *a: generated.append(1) or ([], {}))
    oracle = helpers.FakeOracle()
    rows = Campaign(config, [oracle]).run()
    assert not generated and [r["round"] for r in rows] == [0, 1] and rows[0]["labelled"] > 0


def test_a_changed_configuration_does_not_resume(make_config):
    Campaign(make_config(), [helpers.FakeOracle()]).run()
    with pytest.raises(ValueError, match="another configuration"):
        Campaign(make_config(level=3, level_scorers={1: "surrogate", 3: "lipinski"}), [helpers.FakeOracle()])


def test_the_search_width_may_change_between_rounds_and_is_reported(make_config):
    Campaign(make_config(), [helpers.FakeOracle()]).run()
    config = make_config(width=0, timeout=50, campaign={**make_config().campaign.__dict__, "rounds": 3})
    campaign = Campaign(config, [helpers.FakeOracle()])
    assert campaign.state["round"] == 3
    rows = campaign.run()
    assert [r.get("width") for r in rows] == [None, 3, 3, 0] and rows[3]["search_timeout"] == 50
    assert "| width |" in open(os.path.join(config.campaign.state_dir, "report.md")).read()


def test_campaign_refuses_a_target_no_oracle_writes_and_other_algorithms(make_config):
    with pytest.raises(ValueError, match="surrogate.target"):
        Campaign(make_config(surrogate={"target": "nothing", "maximize": True, "min_train": 5}), [helpers.FakeOracle()])
    with pytest.raises(ValueError, match="pins one model"):
        Campaign(make_config(surrogate={"target": "fake_target", "maximize": True, "min_train": 5, "version": 1}), [helpers.FakeOracle()])
    with pytest.raises(ValueError, match="nmcs"):
        Campaign(Config(algorithm="nrpa"), [helpers.FakeOracle()])


# ---------------------------------------------------------------------------------------------- config
def test_campaign_and_seed_config():
    config = Config(seed=3, campaign={"label_per_round": {"top": 1, "uncertain": 0, "random": 0}})
    assert config.seed == 3 and config.campaign.label_per_round.top == 1
    for bad in ({"rounds": -1}, {"molecules_per_round": 0}, {"generation_workers": 0}, {"bootstrap_molecules": 0},
                {"label_per_round": {"top": 0, "uncertain": 0, "random": 0}}, {"label_per_round": {"top": -1}},
                {"label_per_round": {"typo": 1}}, {"typo": 1}):
        with pytest.raises(ValueError):
            Config(campaign=bad)


def test_a_campaign_without_a_surrogate_labels_every_candidate_and_trains_nothing(make_config, tmp_path):
    config = make_config(level_scorers={1: "sa_score", 2: "lipinski"},
                         campaign={"rounds": 1, "molecules_per_round": 4, "generation_workers": 2,
                                   "state_dir": str(tmp_path / "state")})
    rows = Campaign(config, [helpers.FakeOracle(), SaOracle()]).run()
    assert [(r["round"], r["kind"]) for r in rows] == [(1, "search")]
    row = rows[0]
    assert row["selected"] == row["candidates"] == row["labelled"] > 0 and 1 <= row["results"] <= 4
    assert "version_trained" not in row and not (tmp_path / "models").exists()
    assert row["oracle_all"] is not None and row["oracle_results"] is not None
    selected = json.loads((tmp_path / "state" / "round_001" / "selected.json").read_text())
    assert [i["slice"] for i in selected.values()].count("result") == row["results"]
    assert {i["slice"] for i in selected.values()} <= {"result", "harvest"}


def test_a_campaign_can_run_gnrpa_searches(make_config, tmp_path):
    config = make_config(algorithm="gnrpa", level_scorers=None, width=None, level=2, harvest=4,
                         gnrpa={"scorer": "surrogate", "iterations": 3},
                         campaign={"rounds": 1, "molecules_per_round": 3, "generation_workers": 2, "bootstrap_molecules": 40,
                                   "label_per_round": {"top": 3, "uncertain": 1, "random": 1}, "state_dir": str(tmp_path / "state")})
    rows = Campaign(config, [helpers.FakeOracle(), SaOracle()]).run()
    assert [r["kind"] for r in rows] == ["bootstrap", "search"]
    assert rows[1]["searches"] == 3 and rows[1]["candidates"] > 3 and rows[1]["searches_failed"] == 0


# ---------------------------------------------------------------------------------------- consensus label
class TwoColumnOracle:
    """Writes `a` (heavy atoms) and, except for `skip_b`, `b` (10 - heavy atoms)."""
    name, columns = "two", ("a", "b")

    def __init__(self, skip_b=()):
        from collections import defaultdict
        self.seconds, self.skip_b = defaultdict(float), set(skip_b)

    def label(self, smiles):
        out = []
        for s in smiles:
            n = float(Chem.MolFromSmiles(s).GetNumHeavyAtoms())
            out.append({"a": n} if s in self.skip_b else {"a": n, "b": 10.0 - n})
        return out

    def close(self):
        pass


def test_the_consensus_label_is_the_weakest_normalised_component(tmp_path):
    consensus = Config(oracle={"consensus": {"combine": "min", "components": [
        {"column": "a", "worst": 0.0, "best": 10.0}, {"column": "b", "worst": 0.0, "best": 10.0}]}}).oracle.consensus
    buffer = Buffer(str(tmp_path / "buf"))
    label_molecules([TwoColumnOracle(skip_b=["CCCC"])], buffer, ["CC", "CCCC", "CCCCCC"], 1, {}, consensus)
    row = lambda s: buffer.row(s)["values"]
    assert row("CC")["binding_consensus"] == pytest.approx(0.2)                  # min(0.2, 0.8)
    assert row("CCCCCC")["binding_consensus"] == pytest.approx(0.4)              # min(0.6, 0.4)
    assert "binding_consensus" not in row("CCCC")                               # a component is missing: no label
    mean = Config(oracle={"consensus": {"combine": "mean", "components": consensus.components}}).oracle.consensus
    label_molecules([TwoColumnOracle()], buffer, ["CC", "CCCCC", "CCC"], 1, {}, mean)
    assert row("CCC")["binding_consensus"] == pytest.approx(0.5)                 # mean(0.3, 0.7)
    assert row("CC")["binding_consensus"] == pytest.approx(0.2)                  # an existing value is never overwritten


def test_consensus_configuration_and_the_campaign_check(tmp_path):
    for bad in ({"combine": "max"}, {"components": [{"column": "a", "worst": 1, "best": 1}]},
                {"components": [{"column": "a", "worst": 0, "best": 1}, {"column": "a", "worst": 0, "best": 2}]},
                {"components": [{"column": "a", "worst": 0}]}, {"components": "a"}):
        with pytest.raises(ValueError):
            Config(oracle={"consensus": bad})
    assert not Config().oracle.consensus.used and Config(surrogate={"target": "binding_consensus"}).surrogate.higher_is_better
    config = Config(surrogate={"target": "binding_consensus"},
                    oracle={"consensus": {"components": [{"column": "a", "worst": 0, "best": 10}, {"column": "zz", "worst": 0, "best": 1}]}},
                    campaign={"state_dir": str(tmp_path / "state")}, paths={"buffer_dir": str(tmp_path / "b"), "model_dir": str(tmp_path / "m")})
    with pytest.raises(ValueError, match="zz"):
        Campaign(config, [TwoColumnOracle()])


def test_pool_workers_start_with_one_math_thread_and_the_environment_is_restored(monkeypatch):
    import os
    from campaign.generate import _worker_threads
    from settings.config import Config

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "7")
    with _worker_threads(Config()):
        assert os.environ["OMP_NUM_THREADS"] == os.environ["OPENBLAS_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "1"
    assert "OMP_NUM_THREADS" not in os.environ and os.environ["OPENBLAS_NUM_THREADS"] == "7"
    with _worker_threads(Config(net={"predict_threads": 3})):
        assert os.environ["OMP_NUM_THREADS"] == "3"
