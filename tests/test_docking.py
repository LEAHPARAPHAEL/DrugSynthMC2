"""scoring.vina (the docking pipeline) against fake scrub.py / obabel / vina / vina-gpu executables
(tests/fake_bin): success, fallback, failures, cleanup, search depth."""

import os

import pytest

from scoring.base import FAILED_DOCKING_SCORE
from scoring import vina as docking

FAKE_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_bin")
sys_path_helper = os.path.join(FAKE_BIN, "fake_common.py")

PROTEIN = "tst"


def expected_affinity(smiles):
    import importlib.util

    spec = importlib.util.spec_from_file_location("fake_common", sys_path_helper)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.affinity_for(smiles)


def dock(smiles, search_depth=16):
    return docking.docking_score(PROTEIN, smiles, search_depth)


@pytest.fixture
def fake_docking(monkeypatch, tmp_path):
    """Receptor files in the cwd, fake executables first on PATH, call log."""
    os.makedirs(f"data/proteins/{PROTEIN}/{PROTEIN}_structures", exist_ok=True)
    with open(f"data/proteins/{PROTEIN}/{PROTEIN}_box.txt", "w") as f:
        f.write("center_x = 0\n")
    with open(f"data/proteins/{PROTEIN}/{PROTEIN}_structures/{PROTEIN}.pdbqt", "w") as f:
        f.write("ATOM\n")
    log = tmp_path / "calls.log"
    log.write_text("")
    monkeypatch.setenv("PATH", FAKE_BIN + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_BIN_LOG", str(log))
    for var in ("FAKE_SCRUB_MODE", "FAKE_OBABEL_MODE", "FAKE_VINA_MODE", "FAKE_VINA_GPU_MODE"):
        monkeypatch.delenv(var, raising=False)
    from settings.config import Config, activate

    activate(Config(vina={"gpu_bin": os.path.join(FAKE_BIN, "vina_gpu"), "opencl_path": FAKE_BIN}))
    yield log


def calls(log):
    return [line.split()[0] for line in log.read_text().splitlines()]


def leftover_ligand_files():
    d = f"result/{PROTEIN}_pdbqt"
    return sorted(f for f in os.listdir(d) if f.startswith("lig_")) if os.path.isdir(d) else []


# ---- pure parsing -----------------------------------------------------------

TABLE = """\
mode |   affinity | dist from best mode
     | (kcal/mol) | rmsd l.b.| rmsd u.b.
-----+------------+----------+----------
   1        -7.5      0.000      0.000
   2        -6.1      1.200      2.300
Writing output ... done.
"""


def test_extract_and_parse_affinity_table():
    table = docking.extract_affinity_table_from_stdout(TABLE, stop_prefix="Writing")
    assert docking.parse_affinity_values_from_table(table) == [-7.5, -6.1]
    assert docking.extract_affinity_table_from_stdout("no table here") == ""
    assert docking.parse_affinity_values_from_table("") == []


# ---- docking_score ------------------------------------------------------------

def test_gpu_success_returns_best_affinity_and_cleans_up(fake_docking):
    assert dock("CCO") == pytest.approx(expected_affinity("CCO"))
    assert calls(fake_docking) == ["scrub.py", "obabel", "vina_gpu"]
    assert leftover_ligand_files() == []
    # per-process affinity log for inspection; the shared data/proteins/<protein>.txt is gone
    assert os.path.getsize(f"result/{PROTEIN}_pdbqt/last_docking_{os.getpid()}.txt") > 0
    assert not os.path.exists(f"data/proteins/{PROTEIN}.txt")


def test_ligand_paths_are_unique_per_call_and_short():
    a = docking.ligand_paths(PROTEIN, "CCO")
    b = docking.ligand_paths(PROTEIN, "CCO")
    assert set(a).isdisjoint(b)
    long_name = os.path.basename(docking.ligand_paths(PROTEIN, "C" * 5000)[0])
    assert len(long_name) < 80


def test_search_depth_is_passed_to_vina_gpu(fake_docking):
    dock("CCO", search_depth=9)
    gpu_line = [l for l in fake_docking.read_text().splitlines() if l.startswith("vina_gpu")][0]
    assert "--search_depth 9" in gpu_line
    assert "--num_modes 1" in gpu_line


def test_gpu_failure_falls_back_to_cpu_vina(fake_docking, monkeypatch):
    monkeypatch.setenv("FAKE_VINA_GPU_MODE", "fail")
    assert dock("CCN") == pytest.approx(expected_affinity("CCN"))
    assert calls(fake_docking) == ["scrub.py", "obabel", "vina_gpu", "vina"]


@pytest.mark.parametrize("gpu_mode", ["fail", "crash", "garbage"])
def test_both_engines_failing_gives_failed_score(fake_docking, monkeypatch, gpu_mode):
    monkeypatch.setenv("FAKE_VINA_GPU_MODE", gpu_mode)
    monkeypatch.setenv("FAKE_VINA_MODE", "garbage")
    assert dock("CCC") == FAILED_DOCKING_SCORE
    assert leftover_ligand_files() == []


def test_garbage_gpu_output_falls_back(fake_docking, monkeypatch):
    monkeypatch.setenv("FAKE_VINA_GPU_MODE", "garbage")
    assert dock("CCS") == pytest.approx(expected_affinity("CCS"))
    assert calls(fake_docking)[-1] == "vina"


@pytest.mark.parametrize("var, tool", [("FAKE_SCRUB_MODE", "scrub.py"), ("FAKE_OBABEL_MODE", "obabel")])
def test_ligand_preparation_failure(fake_docking, monkeypatch, var, tool):
    monkeypatch.setenv(var, "fail")
    assert dock("CCF") == FAILED_DOCKING_SCORE
    assert calls(fake_docking)[-1] == tool  # nothing was docked
    assert leftover_ligand_files() == []


def test_empty_pdbqt_is_a_failure(fake_docking, monkeypatch):
    monkeypatch.setenv("FAKE_OBABEL_MODE", "empty")
    assert dock("CCF") == FAILED_DOCKING_SCORE
    assert "vina_gpu" not in calls(fake_docking)
    assert leftover_ligand_files() == []


def test_missing_receptor_gives_failed_score_without_docking(fake_docking):
    os.remove(f"data/proteins/{PROTEIN}/{PROTEIN}_structures/{PROTEIN}.pdbqt")
    assert dock("CCO") == FAILED_DOCKING_SCORE
    assert "vina_gpu" not in calls(fake_docking) and "vina" not in calls(fake_docking)


def test_failures_are_not_remembered(fake_docking, monkeypatch):
    monkeypatch.setenv("FAKE_VINA_GPU_MODE", "fail")
    monkeypatch.setenv("FAKE_VINA_MODE", "fail")
    assert dock("CCN") == FAILED_DOCKING_SCORE
    monkeypatch.delenv("FAKE_VINA_GPU_MODE")
    monkeypatch.delenv("FAKE_VINA_MODE")
    assert dock("CCN") == pytest.approx(expected_affinity("CCN"))  # retried, not poisoned


def test_every_call_docks_again_with_its_own_search_depth(fake_docking):
    """No memo in the pipeline (the engine's ScoreCache does that): each call runs Vina-GPU."""
    dock("CCO", search_depth=8)
    dock("CCO", search_depth=16)
    lines = [l for l in fake_docking.read_text().splitlines() if l.startswith("vina_gpu")]
    assert len(lines) == 2
    assert "--search_depth 8" in lines[0] and "--search_depth 16" in lines[1]


def test_vina_scorer_end_to_end(fake_docking):
    from game import smiles_gen as G
    from scoring.vina import VinaScorer

    st = G.State.new()
    st.tokens = list("CCO")
    assert VinaScorer(PROTEIN, 16).score(st) == pytest.approx(expected_affinity("CCO"))
