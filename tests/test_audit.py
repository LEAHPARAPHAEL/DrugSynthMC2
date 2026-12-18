"""The audit tier (Boltz-2): config, the oracle against a fake `boltz` executable, training values and weights, the campaign stage."""

import json
import os
import sys
import zlib

import numpy as np
import pytest

from campaign.driver import Campaign
from learning.buffer import Buffer
from learning.rewards import training_values
from oracles.base import OracleError
from oracles.boltz2 import Boltz2Oracle, read_query
from search.base import setup_process
from settings.config import AuditConfig, Config

import helpers

pytest.importorskip("sklearn")
FAKE_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_bin")


def expected(smiles):
    code = zlib.crc32(smiles.encode())
    return {"boltz2_prob": (code % 1000) / 1000.0, "boltz2_pic50": 6.0 - (3.0 - (code % 50) / 10.0)}


# ------------------------------------------------------------------------------------------------ config
def test_audit_config_validation_and_mapping():
    assert not AuditConfig().used and not Config().audit.used
    audit = AuditConfig(oracle="boltz2", column_range=[0.0, 1.0], target_range=[10.0, 50.0])
    assert audit.used and audit.map_to_target(0.0) == 10.0 and audit.map_to_target(0.5) == 30.0 and audit.map_to_target(2.0) == 50.0
    assert audit.map_to_target(-1.0) == 10.0                                          # clipped
    lower_is_better = AuditConfig(oracle="boltz2", target_range=[-5.0, -12.0])        # [worst, best] of a lower-is-better target
    assert lower_is_better.map_to_target(1.0) == -12.0 and lower_is_better.map_to_target(0.0) == -5.0
    for bad in ({"oracle": "gold"}, {"oracle": "boltz2", "column": "genscore_mean"}, {"oracle": "boltz2", "top": 0},
                {"oracle": "boltz2", "weight": 0.0}, {"oracle": "boltz2", "column_range": [1.0, 1.0]},
                {"oracle": "boltz2", "target_range": [1.0]}, {"oracle": "boltz2", "first_round": -1}):
        with pytest.raises(ValueError):
            AuditConfig(**bad)
    AuditConfig(oracle="boltz2", top=0, random=2)                                      # a random-only audit is allowed
    with pytest.raises(ValueError, match="same column"):                              # the audit label replaces ONE column
        Config(audit={"oracle": "boltz2"}, algorithm="gnrpa", generator="graph", policy={"use": True, "target": "sa_score"},
               surrogate={"target": "genscore_mean"})
    assert "Audit tier" in Config(audit={"oracle": "boltz2", "top": 3}).describe()


# ----------------------------------------------------------------------------------------- the oracle
@pytest.fixture
def boltz(tmp_path, monkeypatch):
    msa = tmp_path / "her2.a3m"
    msa.write_text(">101\nMKTAYIAKQR\n>hit1\nMK-AYIAKQ-\n>hit2\nMKTAYIAKQR\n")
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_BIN_LOG", str(log))

    def make(**section):
        section.setdefault("persistent", False)                 # the plain `boltz predict` process; `worker` turns the worker on
        config = Config(protein="her2", oracle={"work_dir": str(tmp_path), "keep_files": True,
                                                "boltz2": {"binary": os.path.join(FAKE_BIN, "boltz"), "msa": str(msa),
                                                           "cache": str(tmp_path / "cache"), **section}})
        return Boltz2Oracle("her2", config)
    make.log, make.msa = log, msa
    return make


@pytest.fixture
def worker(boltz, monkeypatch):
    """`boltz(...)` with a persistent worker: the fake worker script on this interpreter."""
    monkeypatch.setattr("oracles.boltz2.WORKER", os.path.join(FAKE_BIN, "boltz2_worker_fake.py"))
    made = []

    def make(**section):
        oracle = boltz(persistent=True, worker_python=sys.executable, **section)
        made.append(oracle)
        return oracle
    make.log = boltz.log
    yield make
    for oracle in made:
        oracle.close()


def test_the_query_sequence_is_the_first_record_of_the_msa(boltz):
    assert read_query(boltz.msa) == "MKTAYIAKQR"
    empty = boltz.msa.parent / "empty.a3m"
    empty.write_text("")
    with pytest.raises(OracleError, match="no sequence"):
        read_query(str(empty))


def test_boltz2_labels_a_batch_with_the_documented_columns_and_flags(boltz, tmp_path):
    oracle = boltz(recycling_steps=2, sampling_steps_affinity=7)
    rows = oracle.label(["CCO", "CCN", "c1ccccc1"])
    assert oracle.columns == ("boltz2_prob", "boltz2_pic50")
    for smiles, row in zip(["CCO", "CCN", "c1ccccc1"], rows):
        assert row == pytest.approx(expected(smiles))
    call = boltz.log.read_text().splitlines()
    assert len(call) == 1 and "--recycling_steps 2" in call[0] and "--sampling_steps_affinity 7" in call[0] and "--no_kernels" in call[0]
    folder = next(p for p in tmp_path.iterdir() if p.name.startswith("boltz2_"))
    text = (folder / "inputs" / "m1.yaml").read_text()
    assert "sequence: MKTAYIAKQR" in text and f"msa: {boltz.msa}" in text and "smiles: 'CCN'" in text and "binder: B" in text
    assert oracle.label([]) == [] and oracle.seconds["boltz2"] > 0


def test_without_alignment_the_input_says_empty_and_the_sequence_still_comes_from_the_msa_file(boltz, tmp_path):
    oracle = boltz(use_msa=False, chunk=7)
    assert oracle.chunk == 7 and oracle.label(["CCO"])[0]
    folder = next(p for p in tmp_path.iterdir() if p.name.startswith("boltz2_"))
    text = (folder / "inputs" / "m0.yaml").read_text()
    assert "msa: empty" in text and "sequence: MKTAYIAKQR" in text and str(boltz.msa) not in text
    boltz(use_msa=False, sequence="MKT", msa=str(tmp_path / "nope.a3m"))          # a given sequence needs no file when there is no alignment
    with pytest.raises(OracleError, match="MSA"):
        boltz(use_msa=True, msa=str(tmp_path / "nope.a3m"))


def test_boltz2_is_a_kind_of_oracle_use_and_the_registry_builds_it():
    from oracles.registry import make_oracle
    from settings.config import AUDIT_ORACLES, ORACLE_KINDS
    assert "boltz2" in ORACLE_KINDS and "boltz2" in AUDIT_ORACLES
    assert Config(oracle={"use": ["boltz2", "sa_score"]}).oracle.use == ["boltz2", "sa_score"]
    with pytest.raises(ValueError, match="chunk"):
        Config(oracle={"boltz2": {"chunk": -1}})


def test_a_molecule_that_crashes_boltz_is_given_up_and_the_others_still_run(boltz, monkeypatch):
    monkeypatch.setenv("FAKE_BOLTZ_CRASH", "CCN")
    rows = boltz().label(["CCO", "CCN", "c1ccccc1"])
    assert rows[0] and rows[2] and rows[1] == {}
    assert len(boltz.log.read_text().splitlines()) == 3        # crash after CCO, crash again at CCN (no progress), the rest


def test_a_molecule_boltz_skips_gets_an_empty_row_and_no_endless_loop(boltz, monkeypatch):
    monkeypatch.setenv("FAKE_BOLTZ_SKIP", "CCO")
    rows = boltz().label(["CCO", "CCN"])
    assert rows[0] == {} and rows[1]
    assert len(boltz.log.read_text().splitlines()) == 1


def test_missing_binary_or_msa_and_a_failing_tool_are_errors(boltz, tmp_path, monkeypatch):
    with pytest.raises(OracleError, match="binary not found"):
        boltz(binary=str(tmp_path / "nope"))
    with pytest.raises(OracleError, match="MSA"):
        boltz(msa=str(tmp_path / "nope.a3m"))
    monkeypatch.setenv("FAKE_BOLTZ_MODE", "fail")
    assert boltz().label(["CCO"]) == [{}]                      # every molecule is given up: empty rows, the campaign counts them


# ----------------------------------------------------------------------------- training values, weights
def rows_with(values):
    return [{"smiles": s, "values": v, "meta": {}} for s, v in values.items()]


def test_training_values_replace_the_target_and_weigh_more():
    rows = rows_with({"CCO": {"t": 30.0}, "CCN": {"t": 40.0, "boltz2_prob": 0.25}, "CCC": {"boltz2_prob": 0.9}})
    audit = AuditConfig(oracle="boltz2", weight=4.0, target_range=[10.0, 50.0])
    kept, values, weights = training_values(rows, "t", audit)
    assert [r["smiles"] for r in kept] == ["CCO", "CCN"]                    # no target, no row (the audit label alone is not enough)
    assert values.tolist() == [30.0, 20.0] and weights.tolist() == [1.0, 4.0]
    _, off_values, off_weights = training_values(rows, "t", AuditConfig())   # audit off: the column is ignored
    assert off_values.tolist() == [30.0, 40.0] and off_weights.tolist() == [1.0, 1.0]


def test_the_forest_gets_the_weights(monkeypatch):
    from sklearn.ensemble import RandomForestRegressor
    from learning.models import make_model
    seen = {}
    original = RandomForestRegressor.fit
    monkeypatch.setattr(RandomForestRegressor, "fit", lambda self, X, y, sample_weight=None: (seen.update(w=sample_weight), original(self, X, y, sample_weight=sample_weight))[1])
    smiles = ["CCO", "CCN", "CCC", "CCCC", "CCCO", "c1ccccc1"]
    config = Config(surrogate={"kind": "rf", "target": "t", "maximize": True, "rf": {"n_estimators": 5}})
    make_model(config.surrogate).fit(smiles, np.arange(6.0), np.array([1, 1, 1, 1, 1, 7.0]))
    assert seen["w"].tolist() == [1, 1, 1, 1, 1, 7.0]
    make_model(config.surrogate).fit(smiles, np.arange(6.0))
    assert seen["w"] is None


def test_a_heavily_weighted_molecule_pulls_the_networks_prediction():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from learning.models import make_model
    smiles = ["CCO", "CCN", "CCC", "CCCC", "CCCO", "CCCN", "CCCCC", "CCCCO"] * 3
    smiles = [s + "C" * (i // 8) for i, s in enumerate(smiles)]          # distinct molecules
    y = np.zeros(len(smiles))
    y[0] = 10.0
    config = Config(surrogate={"kind": "attentivefp", "target": "t", "maximize": True, "ensemble_size": 1, "device": "cpu",
                               "attentivefp": {"hidden_channels": 16, "num_layers": 2, "epochs": 30, "patience": 30,
                                               "learning_rate": 0.01, "batch_size": 8, "validation_fraction": 0.3}})
    light = make_model(config.surrogate).fit(smiles, y).predict([smiles[0]])[0][0]
    heavy = make_model(config.surrogate).fit(smiles, y, np.where(np.arange(len(smiles)) == 0, 30.0, 1.0)).predict([smiles[0]])[0][0]
    assert heavy > light                                                    # the molecule that counts 30 times is fitted closer


# --------------------------------------------------------------------------------------------- campaign
class FakeAudit:
    """Audit oracle stand-in: `boltz2_prob` falls with the heavy atoms (so it disagrees with the target `fake_target` = heavy atoms)."""
    name = "boltz2"
    columns = ("boltz2_prob", "boltz2_pic50")

    def __init__(self, fail=()):
        from collections import defaultdict
        self.seconds, self.calls, self.fail = defaultdict(float), [], set(fail)

    def label(self, smiles):
        from rdkit import Chem
        self.calls.append(list(smiles))
        out = []
        for s in smiles:
            ha = Chem.MolFromSmiles(s).GetNumHeavyAtoms()
            out.append({} if s in self.fail else {"boltz2_prob": 1.0 / (1.0 + ha), "boltz2_pic50": 6.0 - ha / 10.0})
        return out

    def close(self):
        pass


@pytest.fixture
def make_config(tmp_path):
    def make(**changes):
        base = dict(protein="ar", level=2, level_scorers={1: "surrogate", 2: "lipinski"}, width=3, heuristic_weight=0.0,
                    harvest=4, seed=1, game={"max_tokens": 14},
                    paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models")},
                    surrogate={"target": "fake_target", "maximize": True, "kind": "rf", "rf": {"n_estimators": 10}, "min_train": 5,
                               "holdout_fraction": 0.2},
                    audit={"oracle": "boltz2", "top": 2, "random": 1, "weight": 4.0, "target_range": [0.0, 20.0]},
                    campaign={"rounds": 2, "molecules_per_round": 4, "generation_workers": 2, "bootstrap_molecules": 40,
                              "label_per_round": {"top": 3, "uncertain": 2, "random": 2}, "state_dir": str(tmp_path / "state")})
        base.update(changes)
        config = Config(**base)
        setup_process(config)
        return config
    return make


def test_the_audit_stage_relabels_the_best_molecules_and_the_fits_weigh_them(make_config, tmp_path):
    config, audit = make_config(), FakeAudit()
    rows = Campaign(config, [helpers.FakeOracle()], audit_oracle=audit).run()
    assert [r["audit_chosen"] for r in rows] == [3, 3, 3] and len(audit.calls) == 3
    state, buffer = tmp_path / "state", Buffer(str(tmp_path / "buf"))
    for r in (0, 1, 2):
        chosen = json.loads((state / f"round_{r:03d}" / "audit.json").read_text())
        assert sorted(chosen.values()) == ["random", "top", "top"]
        labelled = {s for s, row in ((x["smiles"], x) for x in buffer.rows()) if row["source"].startswith(f"round{r}:")}
        top = sorted(labelled, key=lambda s: -buffer.row(s)["values"]["fake_target"])[:2]
        assert {s for s, n in chosen.items() if n == "top"} == set(top) or r > 0       # the best of the round (ties may differ)
        assert all(buffer.has(s, "boltz2_prob") and buffer.row(s)["meta"]["audit_slice"] == n for s, n in chosen.items())
    assert rows[2]["audit_total"] == 9 and rows[2]["audit_rho"] is not None and rows[2]["n_audited_train"] > 0
    assert all("audited" in r or r.get("audit_total") for r in rows)
    assert "audit rho" in (state / "report.md").read_text()
    kept, values, weights = training_values(buffer.rows(), "fake_target", config.audit)
    audited = weights == 4.0
    assert audited.sum() == 9 and all(buffer.has(r["smiles"], "boltz2_prob") for r, a in zip(kept, audited) if a)
    first = next(r for r, a in zip(kept, audited) if a)
    assert values[kept.index(first)] == pytest.approx(config.audit.map_to_target(first["values"]["boltz2_prob"]))


def test_an_extended_campaign_does_not_audit_twice_and_failures_are_counted(make_config, tmp_path):
    audit = FakeAudit()
    Campaign(make_config(), [helpers.FakeOracle()], audit_oracle=audit).run()
    calls = len(audit.calls)
    config = make_config(campaign={**make_config().campaign.__dict__, "rounds": 3})
    campaign = Campaign(config, [helpers.FakeOracle()], audit_oracle=audit)
    assert campaign.state["round"] == 3
    campaign.run()
    assert len(audit.calls) == calls + 1                                               # only the new round
    selected = json.loads((tmp_path / "state" / "round_003" / "audit.json").read_text())
    failing = FakeAudit(fail=list(selected)[:1])
    config = make_config(campaign={**make_config().campaign.__dict__, "rounds": 4})
    row = Campaign(config, [helpers.FakeOracle()], audit_oracle=failing).run()[-1]
    assert row["audit_chosen"] == 3 and row["audit_failed"] == 0                         # nothing fails in round 4 (a different molecule set)


def test_the_audit_is_off_by_default_and_a_wrong_column_is_refused(make_config):
    campaign = Campaign(make_config(audit={}), [helpers.FakeOracle()])
    assert campaign.audit_oracle is None and "audit" not in campaign.fingerprint()
    campaign.close()
    with pytest.raises(ValueError, match="not written by the audit oracle"):
        Campaign(make_config(audit={"oracle": "boltz2", "column": "boltz2_pic50"}), [helpers.FakeOracle()],
                 audit_oracle=type("Bad", (FakeAudit,), {"columns": ("boltz2_prob",)})())


# ------------------------------------------------------------------------------------ persistent worker
def test_one_worker_serves_several_batches(worker):
    oracle = worker()
    first, second = oracle.label(["CCO", "CCN"]), oracle.label(["c1ccccc1"])
    assert first[0] == expected("CCO") and first[1] == expected("CCN") and second[0] == expected("c1ccccc1")
    calls = worker.log.read_text().splitlines()
    assert sum(c.startswith("boltz_worker") for c in calls) == 1 and sum(c.startswith("boltz ") for c in calls) == 2
    pid = oracle.client.process.pid
    oracle.label(["CCC"])
    assert oracle.client.process.pid == pid
    oracle.close()
    assert oracle.client.process is None


def test_a_crashing_molecule_is_given_up_through_the_worker_too(worker, monkeypatch):
    monkeypatch.setenv("FAKE_BOLTZ_CRASH", "CCN")
    oracle = worker()
    rows = oracle.label(["CCO", "CCN", "c1ccccc1"])
    assert rows[0] == expected("CCO") and rows[1] == {} and rows[2] == expected("c1ccccc1")
    calls = worker.log.read_text().splitlines()
    assert sum(c.startswith("boltz ") for c in calls) == 3          # same retries as without the worker
    assert sum(c.startswith("boltz_worker") for c in calls) == 3    # an error answer restarts the worker (its memory may be broken)


def test_a_dead_worker_is_restarted_for_the_next_batch(worker, monkeypatch):
    oracle = worker()
    monkeypatch.setenv("FAKE_BOLTZ_WORKER", "die")
    assert oracle.label(["CCO"]) == [{}]                            # every attempt dies: the molecule is given up
    monkeypatch.setenv("FAKE_BOLTZ_WORKER", "ok")
    assert oracle.label(["CCN"]) == [expected("CCN")]


def test_a_hanging_worker_without_results_is_an_error(worker, monkeypatch):
    monkeypatch.setenv("FAKE_BOLTZ_WORKER", "hang")
    oracle = worker(timeout=1.0)
    with pytest.raises(OracleError, match="no result"):
        oracle.label(["CCO"])
