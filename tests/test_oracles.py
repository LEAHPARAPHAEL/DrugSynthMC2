"""oracles/: the binding oracle (fake Uni-Dock binary, fake GenScore worker, real RDKit and obabel), the SA oracle, the
GenScore client and protocol, ligand preparation, configuration."""

import dataclasses
import io
import json
import os
import shutil
import sys

import pytest
from rdkit import Chem

from oracles.base import Oracle, OracleError
from oracles.binding import BindingOracle, pocket_path
from oracles.genscore import GenscoreClient
from oracles.genscore_worker import serve
from oracles.ligand_prep import embed, prepare_ligands
from oracles.poses import poses_to_mols, read_poses
from oracles.registry import make_oracle, make_oracles
from oracles.qed import QedOracle
from oracles.sa import SaOracle
from settings.config import Config, GenscoreConfig, GninaConfig, UnidockConfig

FAKE_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_bin")
needs_obabel = pytest.mark.skipif(shutil.which("obabel") is None, reason="obabel is not installed")

MOLECULES = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "CCN(CC)CC", "OC1CCCCC1"]


def test_qed_oracle_labels_and_marks_invalid_smiles():
    rows = QedOracle().label(["CC(=O)Nc1ccc(O)cc1", "not a smiles"])
    assert list(rows[0]) == ["qed"] and 0.5 < rows[0]["qed"] <= 1 and rows[1] == {}
    assert make_oracle("qed", "her2", Config()).columns == ("qed",)


# ------------------------------------------------------------------------------------------- SA oracle
def test_sa_oracle_labels_and_marks_invalid_smiles():
    rows = SaOracle().label(["CCO", "not a smiles", "c1ccccc1"])
    assert list(rows[0]) == ["sa_score"] and 1 <= rows[0]["sa_score"] <= 10 and rows[1] == {} and rows[2]["sa_score"] > 0
    assert SaOracle().seconds is not None


# ----------------------------------------------------------------------------------- ligand preparation
def test_embed_makes_a_3d_molecule_with_hydrogens_and_refuses_junk():
    mol = embed("CCO")
    assert mol.GetNumAtoms() == 9 and mol.GetConformer().Is3D()
    assert embed("not a smiles") is None


@needs_obabel
@pytest.mark.parametrize("workers", [1, 2])
def test_prepare_ligands_writes_sdf_and_pdbqt(tmp_path, workers):
    ready = prepare_ligands(["CCO", "junk", "c1ccccc1"], str(tmp_path), seed=0, workers=workers)
    assert ready == [0, 2]
    for i in ready:
        assert (tmp_path / f"l{i}.sdf").exists() and (tmp_path / f"l{i}.pdbqt").stat().st_size > 0
    assert not (tmp_path / "l1.pdbqt").exists()


# ------------------------------------------------------------------------------------ GenScore protocol
def test_serve_answers_one_line_per_request_and_reports_errors():
    def score(request):
        if request.get("boom"):
            raise ValueError("bad")
        return {"scores": {"m": {"a": 1.0}}}

    out = io.StringIO()
    serve(score, io.StringIO('{"x": 1}\n\n{"boom": true}\n'), out)
    first, second = [json.loads(l) for l in out.getvalue().splitlines()]
    assert first == {"ok": True, "scores": {"m": {"a": 1.0}}} and not second["ok"] and "bad" in second["error"]


def fake_client(timeout=30.0):
    return GenscoreClient([sys.executable, os.path.join(FAKE_BIN, "genscore_worker_fake.py")], timeout)


def write_named_sdf(path, names):
    writer = Chem.SDWriter(str(path))
    for name in names:
        mol = embed("CCO")
        mol.SetProp("_Name", name)
        writer.write(mol)
    writer.close()


def test_client_scores_and_reuses_one_worker(tmp_path):
    write_named_sdf(tmp_path / "p.sdf", ["3_0", "7_0"])
    client = fake_client()
    try:
        scores = client.score("pocket.pdb", str(tmp_path / "p.sdf"), ["a", "b"], 10.0)
        assert scores == {"a": {"3_0": 0.03, "7_0": 0.07}, "b": {"3_0": 1.03, "7_0": 1.07}}
        pid = client.process.pid
        client.score("pocket.pdb", str(tmp_path / "p.sdf"), ["a"], 10.0)
        assert client.process.pid == pid
    finally:
        client.close()
    assert client.process is None


def test_client_reports_an_error_answer(tmp_path, monkeypatch):
    write_named_sdf(tmp_path / "p.sdf", ["1_0"])
    monkeypatch.setenv("FAKE_GENSCORE_MODE", "error")
    client = fake_client()
    try:
        with pytest.raises(OracleError, match="model exploded"):
            client.score("pocket.pdb", str(tmp_path / "p.sdf"), ["a"], 10.0)
    finally:
        client.close()


def test_client_restarts_a_dead_worker(tmp_path, monkeypatch):
    write_named_sdf(tmp_path / "p.sdf", ["1_0"])
    client = fake_client()
    monkeypatch.setenv("FAKE_GENSCORE_MODE", "die")
    try:
        with pytest.raises(OracleError, match="died"):
            client.score("pocket.pdb", str(tmp_path / "p.sdf"), ["a"], 10.0)
        monkeypatch.setenv("FAKE_GENSCORE_MODE", "ok")
        assert client.score("pocket.pdb", str(tmp_path / "p.sdf"), ["a"], 10.0) == {"a": {"1_0": 0.01}}
    finally:
        client.close()


def test_client_kills_a_hanging_worker(tmp_path, monkeypatch):
    write_named_sdf(tmp_path / "p.sdf", ["1_0"])
    monkeypatch.setenv("FAKE_GENSCORE_MODE", "hang")
    client = fake_client(timeout=1.0)
    with pytest.raises(OracleError, match="timed out"):
        client.score("pocket.pdb", str(tmp_path / "p.sdf"), ["a"], 10.0)
    client.close()


# ------------------------------------------------------------------------------------- binding oracle
def unidock_genscore(protein, config, genscore=None):
    """The kind `unidock_genscore`; `genscore` replaces the worker client."""
    return BindingOracle(protein, config, "unidock", True, client=genscore)


def gnina_genscore(protein, config, genscore=None):
    return BindingOracle(protein, config, "gnina", True, client=genscore)


class FakeGenscore:
    """In-process stand-in for the worker client: records calls, score = model index + 0.01 x molecule index."""

    def __init__(self, drop=()):
        self.calls, self.drop = [], set(drop)

    def score(self, pocket, ligands, models, cutoff):
        names = [m.GetProp("_Name") for m in Chem.SDMolSupplier(ligands)]
        self.calls.append((pocket, names, list(models), cutoff))
        return {m: {n: i + 0.01 * int(n.split("_")[0]) - 0.001 * int(n.split("_")[1]) for n in names if n.split("_")[0] not in self.drop}
                for i, m in enumerate(models)}

    def close(self):
        pass


@pytest.fixture
def protein(tmp_path):
    folder = tmp_path / "proteins" / "tp"
    (folder / "tp_structures").mkdir(parents=True)
    (folder / "tp_box.txt").write_text("center_x = 1\ncenter_y = 2\ncenter_z = 3\nsize_x = 15\nsize_y = 16\nsize_z = 17\n")
    (folder / "tp_structures" / "tp.pdbqt").write_text("ATOM\n")
    (folder / "tp_structures" / "tp_pocket.pdb").write_text("END\n")
    return tmp_path


@pytest.fixture
def config(protein, tmp_path):
    def make(**keys):
        """Keys of any `oracle` section by their own name (`binary` = the Uni-Dock one) or a whole section (`gnina={...}`)."""
        sections = {"unidock": {"binary": os.path.join(FAKE_BIN, "unidock")}, "gnina": {"binary": os.path.join(FAKE_BIN, "gnina")},
                    "genscore": {"models": ["GT_0.0_1", "GT_ft_0.5_1"]}}
        top = {"work_dir": str(tmp_path), "prep_workers": 1}
        for key, value in keys.items():
            if key in sections:                                  # a whole section: config(gnina={"dock_batch_size": 2})
                sections[key].update(value)
            elif key in {f.name for f in dataclasses.fields(GninaConfig)} and key not in {f.name for f in dataclasses.fields(UnidockConfig)}:
                sections["gnina"][key] = value
            elif key in {f.name for f in dataclasses.fields(UnidockConfig)}:
                sections["unidock"][key] = value
            elif key in {f.name for f in dataclasses.fields(GenscoreConfig)}:
                sections["genscore"][key] = value
            else:
                top[key] = value
        return Config(paths={"proteins_dir": str(protein / "proteins")}, vina={"receptor_files": {"tp": "tp.pdbqt"}},
                      oracle={**top, **sections})
    return make


@pytest.fixture
def calls(tmp_path, monkeypatch):
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_BIN_LOG", str(log))
    return lambda: log.read_text().splitlines() if log.exists() else []


@needs_obabel
def test_binding_oracle_labels_a_batch(config, tmp_path, calls):
    fake = FakeGenscore()
    with unidock_genscore("tp", config(), genscore=fake) as oracle:
        rows = oracle.label(MOLECULES)
        assert oracle.columns == ("unidock_affinity", "genscore_GT_0.0_1", "genscore_GT_ft_0.5_1", "genscore_mean")
        assert set(oracle.seconds) == {"ligand preparation", "docking", "genscore"}
    assert len(rows) == 5 and all(set(r) == set(oracle.columns) for r in rows)
    heavy = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in MOLECULES]
    assert [r["unidock_affinity"] for r in rows] == [pytest.approx(-5 - 0.1 * h) for h in heavy]       # the FIRST pose
    assert rows[3]["genscore_GT_0.0_1"] == pytest.approx(0.03) and rows[3]["genscore_GT_ft_0.5_1"] == pytest.approx(1.03)
    assert rows[3]["genscore_mean"] == pytest.approx(0.53)
    pocket, names, models, cutoff = fake.calls[0]
    assert pocket.endswith("tp_pocket.pdb") and cutoff == 10.0 and names == [f"{i}_0" for i in range(5)]
    assert len([c for c in calls() if c.startswith("unidock")]) == 1                                    # one call for the batch
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("oracle_")]                           # cleaned up


@needs_obabel
def test_binding_oracle_splits_batches_and_keeps_order(config, calls):
    fake = FakeGenscore()
    rows = unidock_genscore("tp", config(batch_size=2), genscore=fake).label(MOLECULES)
    assert len(fake.calls) == 3 and len([c for c in calls() if c.startswith("unidock")]) == 3
    assert [r["genscore_GT_0.0_1"] for r in rows] == [pytest.approx(0.0), pytest.approx(0.01), pytest.approx(0.0),
                                                      pytest.approx(0.01), pytest.approx(0.0)]          # index inside its batch


@needs_obabel
def test_docking_calls_are_capped_and_large_ligands_go_in_small_calls(config, calls):
    """Uni-Dock crashes on batches of several large ligands: ordinary ones go `dock_batch_size` at a time, large ones
    `large_dock_batch_size`; the rows keep the input order."""
    smiles = ["CCO", "CCN", "CCCl", "c1ccccc1CC(=O)NCC", "c1ccccc1CC(=O)NCCO", "CCC"]       # the 4th and 5th have >= 12 heavy atoms
    oracle = unidock_genscore("tp", config(dock_batch_size=2, large_ligand_atoms=12, large_dock_batch_size=1), genscore=FakeGenscore())
    sizes = [Chem.MolFromSmiles(x).GetNumHeavyAtoms() for x in smiles]
    chunks = oracle.engine._chunks(smiles, list(range(6)))
    assert chunks == [[0, 1], [2, 5], [3], [4]] and sizes[3] >= 12 > max(sizes[i] for i in (0, 1, 2, 5))
    rows = oracle.label(smiles)
    assert len([c for c in calls() if c.startswith("unidock")]) == 4
    heavy = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles]
    assert [r["unidock_affinity"] for r in rows] == [pytest.approx(-5 - 0.1 * h) for h in heavy]


@needs_obabel
def test_ligands_with_too_many_torsions_are_not_docked(config, calls):
    """Uni-Dock crashes on 48+ torsions, and each crash costs a halving cascade: such ligands are skipped up front."""
    floppy = "C" * 60
    rows = unidock_genscore("tp", config(max_torsions=47), FakeGenscore()).label(["CCO", floppy, "c1ccccc1O"])
    assert rows[1] == {} and rows[0] and rows[2]
    assert len([c for c in calls() if c.startswith("unidock")]) == 1                       # no crash, no retry
    assert unidock_genscore("tp", config(max_torsions=200), FakeGenscore()).label([floppy])[0]       # the limit is a setting


@needs_obabel
def test_binding_oracle_leaves_failed_molecules_empty_and_partial_rows_partial(config, monkeypatch):
    monkeypatch.setenv("FAKE_UNIDOCK_SKIP", "l1")                  # Uni-Dock finds no pose for molecule 1
    rows = unidock_genscore("tp", config(), genscore=FakeGenscore(drop=["3"])).label(["CCO", "c1ccccc1", "junk", "CCN(CC)CC"])
    assert rows[1] == {} and rows[2] == {}                         # no pose / not a molecule
    assert set(rows[0]) >= {"unidock_affinity", "genscore_mean"}
    assert set(rows[3]) == {"unidock_affinity"}                    # docked, but GenScore gave nothing for it


@needs_obabel
def test_binding_oracle_scores_several_poses(config):
    fake = FakeGenscore()
    oracle = unidock_genscore("tp", config(score_poses=3), genscore=fake)
    rows = oracle.label(["CCO", "c1ccccc1O"])
    assert "genscore_best" in oracle.columns and len(fake.calls[0][1]) == 6
    assert rows[1]["genscore_mean"] == pytest.approx(0.51)         # first pose
    assert rows[1]["genscore_best"] == pytest.approx(0.51)         # the fake scores later poses lower (-0.001 each)
    assert rows[1]["unidock_affinity"] == pytest.approx(-5 - 0.1 * 7)


@needs_obabel
def test_binding_oracle_errors(config, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_UNIDOCK_MODE", "fail")
    with pytest.raises(OracleError, match="crashed on every ligand"):             # a broken tool is not a bad molecule
        unidock_genscore("tp", config(), genscore=FakeGenscore()).label(["CCO", "CCN"])
    assert unidock_genscore("tp", config(), genscore=FakeGenscore()).label(["CCO"]) == [{}]   # one molecule: just failed
    with pytest.raises(OracleError, match="Uni-Dock binary"):
        unidock_genscore("tp", config(binary=str(tmp_path / "nope")), genscore=FakeGenscore())
    with pytest.raises(OracleError, match="GenScore interpreter"):
        unidock_genscore("tp", config(python=str(tmp_path / "nope")))
    with pytest.raises(OracleError, match="box file"):
        unidock_genscore("other", config(), genscore=FakeGenscore())


@needs_obabel
def test_a_crash_on_a_big_batch_is_retried_in_halves(config, monkeypatch, calls):
    monkeypatch.setenv("FAKE_UNIDOCK_CRASH_OVER", "2")                  # Uni-Dock segfaults on more than 2 ligands at once
    rows = unidock_genscore("tp", config(), genscore=FakeGenscore()).label(MOLECULES)
    assert all(r and "unidock_affinity" in r for r in rows)
    assert len([c for c in calls() if c.startswith("unidock")]) > 1


@needs_obabel
def test_one_ligand_that_crashes_alone_costs_only_itself(config, monkeypatch):
    monkeypatch.setenv("FAKE_UNIDOCK_CRASH_ON", "l2")
    rows = unidock_genscore("tp", config(), genscore=FakeGenscore()).label(MOLECULES)
    assert rows[2] == {} and all(r and "genscore_mean" in r for i, r in enumerate(rows) if i != 2)


@needs_obabel
def test_binding_oracle_keeps_files_on_request(config, tmp_path):
    unidock_genscore("tp", config(keep_files=True), genscore=FakeGenscore()).label(["CCO"])
    kept = [p for p in tmp_path.iterdir() if p.name.startswith("oracle_")]
    assert len(kept) == 1 and (kept[0] / "out" / "l0_out.pdbqt").exists() and (kept[0] / "unidock.log").exists()


def test_pocket_path_sits_next_to_the_receptor():
    assert pocket_path("a/b/her2_3pp0.pdbqt") == "a/b/her2_3pp0_pocket.pdb"


# --------------------------------------------------------------------------------- poses, config, registry
@needs_obabel
def test_poses_follow_the_input_molecule(tmp_path):
    prepare_ligands(["CC(=O)Nc1ccc(O)cc1"], str(tmp_path))
    template = Chem.MolFromMolFile(str(tmp_path / "l0.sdf"), removeHs=False)
    pdbqt = str(tmp_path / "l0.pdbqt")
    atoms = [l for l in open(pdbqt) if l.startswith("ATOM")]
    out = tmp_path / "out.pdbqt"
    out.write_text("MODEL 1\nREMARK VINA RESULT:   -7.100      0.000      0.000\n" + "".join(atoms) + "ENDMDL\n")
    (mol,) = poses_to_mols(template, pdbqt, read_poses(str(out)))
    assert mol.GetProp("unidock_affinity") == "-7.100" and mol.GetNumAtoms() == Chem.RemoveHs(template).GetNumAtoms()
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.MolToSmiles(Chem.RemoveHs(template))


def test_oracle_config_validation():
    assert Config().oracle.use == ["unidock_genscore", "sa_score"]
    for bad in ({"use": []}, {"use": ["nope"]}, {"use": ["sa_score", "sa_score"]}, {"use": ["unidock", "unidock_genscore"]},
                {"use": ["gnina", "gnina_genscore"]}, {"unidock": {"search_mode": "slow"}}, {"genscore": {"score_poses": 10}},
                {"genscore": {"models": ["GT_nope"]}}, {"batch_size": 0}, {"gnina": {"cnn_scoring": "x"}},
                {"gnina": {"exhaustiveness": 0}}, {"unidock": {"typo": 1}}, {"unidock_genscore": {}}):
        with pytest.raises(ValueError):
            Config(oracle=bad)
    assert Config(oracle={"use": ["unidock", "gnina_genscore"]}).oracle.use == ["unidock", "gnina_genscore"]


def test_surrogate_direction_follows_the_oracle_column():
    for column, higher in (("genscore_mean", True), ("gnina_genscore_mean", True), ("gnina_cnn_affinity", True),
                           ("unidock_affinity", False), ("gnina_affinity", False), ("sa_score", False)):
        assert Config(surrogate={"target": column}).surrogate.higher_is_better is higher
    assert Config(surrogate={"target": "mine", "maximize": False}).surrogate.higher_is_better is False
    with pytest.raises(ValueError, match="maximize"):
        Config(surrogate={"target": "mine"})                         # unknown column: the direction must be given


@needs_obabel
def test_unidock_alone_writes_only_its_affinity(config):
    oracle = BindingOracle("tp", config(), "unidock")
    rows = oracle.label(MOLECULES[:2])
    assert oracle.name == "unidock" and oracle.columns == ("unidock_affinity",) and all(set(r) == {"unidock_affinity"} for r in rows)


@needs_obabel
def test_gnina_labels_with_the_cnn_columns(config, calls):
    oracle = BindingOracle("tp", config(), "gnina")
    rows = oracle.label(MOLECULES)
    assert oracle.columns == ("gnina_cnn_affinity", "gnina_cnn_score", "gnina_cnn_variance", "gnina_affinity")
    heavy = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in MOLECULES]
    assert [r["gnina_affinity"] for r in rows] == [pytest.approx(-5 - 0.1 * h) for h in heavy]       # the FIRST pose
    assert [r["gnina_cnn_affinity"] for r in rows] == [pytest.approx(5 + 0.1 * h) for h in heavy]
    assert all(r["gnina_cnn_score"] == pytest.approx(0.9) and r["gnina_cnn_variance"] == pytest.approx(0.1) for r in rows)
    assert len([c for c in calls() if c.startswith("gnina")]) == 1                                    # one call for the batch


@needs_obabel
def test_unidock_poses_are_rescored_by_the_gnina_cnn(config, calls):
    oracle = BindingOracle("tp", config(), "unidock", cnn=True)
    rows = oracle.label(MOLECULES)
    heavy = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in MOLECULES]
    assert oracle.name == "unidock_cnn"
    assert oracle.columns == ("unidock_affinity", "unidock_cnn_affinity", "unidock_cnn_score", "unidock_cnn_variance")
    assert [r["unidock_cnn_affinity"] for r in rows] == [pytest.approx(5 + 0.1 * h) for h in heavy]
    assert all(r["unidock_cnn_score"] == pytest.approx(0.9) for r in rows) and all("unidock_affinity" in r for r in rows)
    assert len([c for c in calls() if c.startswith("gnina")]) == 1                    # one rescoring call, no docking search
    assert not any(c.startswith("gnina") and "--exhaustiveness" in c for c in calls())


@needs_obabel
def test_cnn_rescoring_comes_with_genscore_and_follows_the_settings(config):
    oracle = BindingOracle("tp", config(gnina={"rescore": "minimize", "cnn": "dense", "cpu": 3}), "unidock", True,
                           client=FakeGenscore(), cnn=True)
    assert oracle.name == "unidock_genscore_cnn" and {"genscore_mean", "unidock_cnn_affinity"} <= set(oracle.columns)
    cmd = oracle.rescorer.command("in.sdf", "out.sdf")
    assert "--minimize" in cmd and "--score_only" not in cmd and cmd[cmd.index("--cnn") + 1] == "dense" and cmd[cmd.index("--cpu") + 1] == "3"
    with pytest.raises(OracleError, match="Uni-Dock poses"):
        BindingOracle("tp", config(), "gnina", cnn=True)


def test_cnn_kinds_in_the_configuration():
    assert Config(oracle={"use": ["unidock_genscore_cnn", "gnina", "sa_score"]}).oracle.use[0] == "unidock_genscore_cnn"
    for bad in ({"use": ["unidock_cnn", "unidock_genscore"]}, {"use": ["unidock_cnn", "unidock_genscore_cnn"]}, {"gnina": {"rescore": "x"}}):
        with pytest.raises(ValueError):
            Config(oracle=bad)
    assert Config(surrogate={"target": "unidock_cnn_affinity"}).surrogate.higher_is_better is True
    assert Config(surrogate={"target": "unidock_cnn_variance"}).surrogate.higher_is_better is False


@needs_obabel
def test_gnina_command_follows_the_settings(config, tmp_path):
    gnina = BindingOracle("tp", config(gnina={"exhaustiveness": 3, "box_margin": 2.0, "cnn": "dense", "cpu": 4,
                                              "cnn_scoring": "none"}), "gnina").engine
    cmd = gnina.command("in.sdf", "out.sdf")
    value = lambda flag: cmd[cmd.index(flag) + 1]
    assert value("--exhaustiveness") == "3" and value("--cnn") == "dense" and value("--cpu") == "4" and value("--cnn_scoring") == "none"
    assert (value("--center_x"), value("--size_x"), value("--size_z")) == ("1.0", "19.0", "21.0")      # the box + 2 A on every side
    assert gnina.receptor.endswith("tp.pdbqt")                                                          # no .pdb twin here


@needs_obabel
def test_gnina_genscore_scores_the_gnina_poses_under_its_own_prefix(config):
    fake = FakeGenscore()
    oracle = gnina_genscore("tp", config(), fake)
    rows = oracle.label(["CCO", "c1ccccc1O"])
    assert oracle.name == "gnina_genscore" and "gnina_genscore_mean" in oracle.columns and "genscore_mean" not in oracle.columns
    assert rows[1]["gnina_genscore_mean"] == pytest.approx(0.51) and rows[1]["gnina_genscore_GT_0.0_1"] == pytest.approx(0.01)
    assert set(rows[0]) == set(oracle.columns) and fake.calls[0][1] == ["0_0", "1_0"]


@needs_obabel
def test_gnina_batches_missing_poses_and_crashes(config, monkeypatch, calls):
    monkeypatch.setenv("FAKE_GNINA_SKIP", "l1")
    rows = BindingOracle("tp", config(gnina={"dock_batch_size": 2}), "gnina").label(MOLECULES)
    assert rows[1] == {} and all(r for i, r in enumerate(rows) if i != 1)
    assert len([c for c in calls() if c.startswith("gnina")]) == 3                                    # 5 ligands, 2 per call
    monkeypatch.delenv("FAKE_GNINA_SKIP")
    monkeypatch.setenv("FAKE_GNINA_CRASH_OVER", "1")                                                    # every call of 2+ crashes: halved
    rows = BindingOracle("tp", config(gnina={"dock_batch_size": 4}), "gnina").label(MOLECULES)
    assert all(r and "gnina_affinity" in r for r in rows)
    monkeypatch.setenv("FAKE_GNINA_MODE", "fail")
    with pytest.raises(OracleError, match="crashed on every ligand"):
        BindingOracle("tp", config(), "gnina").label(["CCO", "CCN"])
    with pytest.raises(OracleError, match="GNINA binary"):
        BindingOracle("tp", config(gnina={"binary": "/nope"}), "gnina")


def test_registry_builds_the_configured_oracles():
    config = Config(oracle={"use": ["sa_score"]})
    assert [o.name for o in make_oracles("her2", config)] == ["sa_score"]
    with pytest.raises(ValueError, match="unknown oracle"):
        make_oracle("nope", "her2", config)
    assert issubclass(SaOracle, Oracle)
