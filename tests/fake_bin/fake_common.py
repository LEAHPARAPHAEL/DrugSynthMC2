"""Shared bits of the fake docking tool-chain (stdlib only).

Behaviour is driven by environment variables so tests can inject failures:
  FAKE_BIN_LOG    file every call is appended to ("<tool> <args...>")
  FAKE_SCRUB_MODE / FAKE_OBABEL_MODE / FAKE_VINA_MODE / FAKE_VINA_GPU_MODE
                  "ok" (default), "fail" (exit 1), "garbage" (exit 0, no
                  affinity table), "crash" (SIGSEGV-like exit code -11),
                  "empty" (obabel only: create an empty PDBQT)
"""
import os
import sys
import zlib


def log_call(tool):
    path = os.environ.get("FAKE_BIN_LOG")
    if path:
        with open(path, "a") as f:
            f.write(tool + " " + " ".join(sys.argv[1:]) + "\n")


def mode(var):
    return os.environ.get(var, "ok")


def affinity_for(smiles):
    """Deterministic affinity of a SMILES (tests recompute it with this)."""
    return -(5.0 + (zlib.crc32(smiles.encode()) % 300) / 10.0)


def die(code, message="fake tool failure"):
    sys.stderr.write(message + "\n")
    if code < 0:
        os.kill(os.getpid(), -code)
    sys.exit(code)
