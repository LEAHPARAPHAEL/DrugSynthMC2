#!/usr/bin/env python3
"""Fake Scrubber: `scrub.py SMILES -o out.sdf ...` writes the SMILES into the SDF."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_common import die, log_call, mode  # noqa: E402

log_call("scrub.py")
m = mode("FAKE_SCRUB_MODE")
if m == "fail":
    die(1, "scrub failed")
smiles = sys.argv[1]
out = sys.argv[sys.argv.index("-o") + 1]
with open(out, "w") as f:
    f.write(f"SMILES {smiles}\n$$$$\n")
