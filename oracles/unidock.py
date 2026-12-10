"""Uni-Dock (GPU docking with the Vina scoring function) on a batch of ligand PDBQT files: ONE call for the whole batch."""

import logging
import os
import subprocess

from oracles.base import OracleError, ToolCrash

logger = logging.getLogger(__name__)


def read_box(path):
    """{'center': [x, y, z], 'size': [x, y, z]} from a Vina box file (`center_x = ...` lines)."""
    values = {}
    for line in open(path):
        if "=" in line:
            key, value = line.split("=")
            values[key.strip()] = float(value)
    return {"center": [values[f"center_{a}"] for a in "xyz"], "size": [values[f"size_{a}"] for a in "xyz"]}


class UniDock:
    def __init__(self, settings, receptor, box_file):
        self.settings, self.receptor = settings, receptor
        self.box = read_box(box_file)
        self.binary = os.path.expanduser(settings.unidock)

    def check(self):
        for what, path in (("Uni-Dock binary (oracle.unidock_genscore.unidock)", self.binary), ("receptor", self.receptor)):
            if not os.path.exists(path):
                raise OracleError(f"{what} not found: {path}")

    def dock(self, directory, names):
        """Dock `<directory>/<name>.pdbqt` for every name; poses go to `<directory>/out/<name>_out.pdbqt`.
        Molecules Uni-Dock gives no pose for simply have no output file."""
        sg = self.settings
        out = os.path.join(directory, "out")
        os.makedirs(out, exist_ok=True)
        index = os.path.join(directory, "ligands.txt")
        with open(index, "w") as handle:
            handle.write("\n".join(os.path.abspath(os.path.join(directory, n + ".pdbqt")) for n in names) + "\n")
        cmd = [self.binary, "--receptor", self.receptor, "--ligand_index", index,
               *sum(([f"--center_{a}", str(c)] for a, c in zip("xyz", self.box["center"])), []),
               *sum(([f"--size_{a}", str(s)] for a, s in zip("xyz", self.box["size"])), []),
               "--dir", out, "--search_mode", sg.search_mode, "--num_modes", str(sg.num_modes), "--seed", str(sg.seed)]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=sg.timeout)
        except subprocess.TimeoutExpired:
            raise OracleError(f"Uni-Dock timed out after {sg.timeout:.0f} s on {len(names)} ligands")
        with open(os.path.join(directory, "unidock.log"), "a") as log:
            log.write(done.stdout + done.stderr)
        if done.returncode != 0:
            raise ToolCrash(f"Uni-Dock failed ({done.returncode}): {(done.stderr or done.stdout)[-300:]}")
        return out

    def dock_robust(self, directory, names):
        """`dock`, but a crash splits the batch in halves and retries them (Uni-Dock segfaults on some mixes of ligand
        sizes that each dock fine alone, seen 2026-12-10). Returns the names that got no result: a ligand that crashes
        alone. A crash of EVERY ligand of a batch of several is an environment fault and raises."""
        try:
            self.dock(directory, names)
            return []
        except ToolCrash as crash:
            if len(names) == 1:
                logger.warning("Uni-Dock crashes on %s: %s", names[0], str(crash)[:100])
                stale = os.path.join(directory, "out", names[0] + "_out.pdbqt")
                if os.path.exists(stale):
                    os.remove(stale)
                return list(names)
            logger.warning("Uni-Dock crashed on %d ligands (%s); retrying in two halves", len(names), str(crash)[:60])
            middle = len(names) // 2
            return self.dock_robust(directory, names[:middle]) + self.dock_robust(directory, names[middle:])
