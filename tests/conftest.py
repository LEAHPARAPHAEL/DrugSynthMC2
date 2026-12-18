"""Test environment for DSMC.

DSMC reads data files relative to the working directory and loads
`data/ngrams/ngram_db_app_inv.json` when a run or a pool worker is configured. None of that exists in a bare
checkout, so this module (which pytest imports before any test module):

  1. creates a throw-away working directory with an empty n-gram file and
     chdirs into it (tests build their own synthetic n-gram table in memory);
  2. falls back to a stub `aizynthfinder` package when the real one is not
     installed (the stub is on PYTHONPATH too, so spawn-ed pool workers see it);
  3. stops Python from writing .pyc files into the repo.
"""

import importlib.util
import os
import shutil
import sys
import tempfile

import pytest

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

if importlib.util.find_spec("aizynthfinder") is None:
    _stubs = os.path.join(_TESTS_DIR, "stubs")
    sys.path.insert(0, _stubs)
    os.environ["PYTHONPATH"] = _stubs + os.pathsep + os.environ.get("PYTHONPATH", "")

# The repo root is the import root (`import scoring.registry`, no package prefix); the
# tests chdir into a scratch folder below, so it must be on sys.path explicitly (and on
# PYTHONPATH for spawn-ed pool workers).
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
sys.path.insert(0, _REPO_ROOT)
os.environ["PYTHONPATH"] = _REPO_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

# helpers.py lives next to this file; make it importable as `helpers`.
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

_WORKDIR = tempfile.mkdtemp(prefix="dsmc_tests_")
os.makedirs(os.path.join(_WORKDIR, "data", "ngrams"))
with open(os.path.join(_WORKDIR, "data", "ngrams", "ngram_db_app_inv.json"), "w") as _f:
    _f.write("{}")
os.symlink(os.path.join(_REPO_ROOT, "configs"), os.path.join(_WORKDIR, "configs"))   # presets, as from the repo root
os.chdir(_WORKDIR)


@pytest.fixture(autouse=True)
def clean_outputs():
    """Every test starts without result/ or checkpoint/ files."""
    from utils.result_writer import close_all

    close_all()
    for d in ("result", "checkpoint"):
        shutil.rmtree(d, ignore_errors=True)
    yield


@pytest.fixture(autouse=True)
def serial_search(monkeypatch):
    """Searches run in-process unless a test asks for the worker pool (a config that does not
    name `workers` uses the CPU count: pretend there is one CPU)."""
    from settings import config

    monkeypatch.setattr(config, "cpu_count", lambda: 1)
    # the default pool size of a run with AiZynthFinder is capped by free memory: tests must not depend on the machine
    monkeypatch.setattr(config, "available_memory_gb", lambda: 64.0)


@pytest.fixture(autouse=True)
def default_active_config():
    """Every test starts with the default configuration active (and the default game settings)."""
    from settings.config import Config, activate
    from game import smiles_gen

    activate(Config())
    saved = {name: getattr(smiles_gen.State, name) for name in
             ("NGRAMS", "NGRAM_LEN", "PRUNING_MOVE_TR", "MIN_RING_LEN", "MAX_RING_LEN", "UNOBSERVED_MOVE_LOG_SCORE",
              "MAX_TOKENS", "RING_OPEN_MIN_VALENCE", "MAX_OPEN_RINGS", "SHORTCUTS_USE_BOND_TABLE")}
    yield
    for name, value in saved.items():
        setattr(smiles_gen.State, name, value)
    activate(Config())


def pytest_sessionfinish(session, exitstatus):
    os.chdir(tempfile.gettempdir())
    shutil.rmtree(_WORKDIR, ignore_errors=True)
