"""Uni-Dock (GPU docking with the Vina scoring function): the docking engine of the kinds `unidock` / `unidock_genscore`.

An engine docks ligands that `oracles.ligand_prep` wrote (`l<i>.sdf` / `l<i>.pdbqt` in a batch folder), puts its own
columns into the label rows and returns the poses as RDKit molecules for GenScore.
"""

import logging
import os
import subprocess

from rdkit import Chem

from oracles.base import OracleError, ToolCrash, run_robust
from oracles.poses import poses_to_mols, read_poses

logger = logging.getLogger(__name__)


def read_box(path):
    """{'center': [x, y, z], 'size': [x, y, z]} from a Vina box file (`center_x = ...` lines)."""
    values = {}
    for line in open(path):
        if "=" in line:
            key, value = line.split("=")
            values[key.strip()] = float(value)
    return {"center": [values[f"center_{a}"] for a in "xyz"], "size": [values[f"size_{a}"] for a in "xyz"]}


def torsions(pdbqt_path):
    """Number of torsions of a ligand PDBQT (its `TORSDOF` line); 0 when the file has none."""
    with open(pdbqt_path) as f:
        for line in f:
            if line.startswith("TORSDOF"):
                return int(line.split()[1])
    return 0


def heavy_atoms(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumHeavyAtoms() if mol is not None else 0


class UniDock:
    name = "Uni-Dock"
    columns = ("unidock_affinity",)
    genscore_prefix = ""                      # GenScore columns after Uni-Dock poses: genscore_*  (the names of the first buffers)

    def __init__(self, settings, timeout, receptor, box_file):
        """`settings`: OracleConfig.unidock; `timeout`: OracleConfig.timeout (seconds per call)."""
        self.settings, self.timeout, self.receptor = settings, timeout, receptor
        self.box = read_box(box_file)
        self.binary = os.path.expanduser(settings.binary)

    @property
    def max_poses(self):
        return self.settings.num_modes

    def check(self):
        for what, path in (("Uni-Dock binary (oracle.unidock.binary)", self.binary), ("receptor", self.receptor)):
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
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise OracleError(f"Uni-Dock timed out after {self.timeout:.0f} s on {len(names)} ligands")
        with open(os.path.join(directory, "unidock.log"), "a") as log:
            log.write(done.stdout + done.stderr)
        if done.returncode != 0:
            raise ToolCrash(f"Uni-Dock failed ({done.returncode}): {(done.stderr or done.stdout)[-300:]}")
        return out

    def dock_robust(self, directory, names):
        """`dock`, but a crash splits the batch (see `run_robust`). Returns the names that got no result."""
        def cleanup(name):
            stale = os.path.join(directory, "out", name + "_out.pdbqt")
            if os.path.exists(stale):
                os.remove(stale)

        return run_robust(lambda part: self.dock(directory, part), names, "Uni-Dock", cleanup)

    def run(self, directory, smiles, ready, rows, timed):
        """Dock the ligands `ready` (indices into `smiles`); returns {index: [pose molecules]}, the affinity of the first pose is in `rows`."""
        limit = self.settings.max_torsions
        floppy = [i for i in ready if torsions(os.path.join(directory, f"l{i}.pdbqt")) > limit]
        if floppy:
            logger.warning("Uni-Dock cannot dock %d of %d ligands with more than %d torsions: no label", len(floppy), len(ready), limit)
            ready = [i for i in ready if i not in set(floppy)]
        with timed("docking"):
            crashed = []
            for chunk in self._chunks(smiles, ready):
                crashed += self.dock_robust(directory, [f"l{i}" for i in chunk])
        if len(ready) > 1 and len(crashed) == len(ready):
            raise OracleError(f"Uni-Dock crashed on every ligand of a batch of {len(ready)}: see {directory}/unidock.log")
        return self._collect_poses(directory, ready, rows)

    def _chunks(self, smiles, ready):
        """Molecule indices grouped into Uni-Dock calls. Uni-Dock segfaults on batches of several LARGE ligands (6 or more
        with 35+ heavy atoms crashed in 2 of 3 trials, 3 never did; batches of smaller ligands were safe up to 32-64), so
        large ligands go in calls of `large_dock_batch_size` and the others in calls of `dock_batch_size`."""
        sg = self.settings
        large = [i for i in ready if heavy_atoms(smiles[i]) >= sg.large_ligand_atoms]
        rest = [i for i in ready if i not in set(large)]
        chunks = []
        for group, size in ((rest, sg.dock_batch_size), (large, sg.large_dock_batch_size)):
            chunks += [group[k:k + size] for k in range(0, len(group), size)]
        return chunks

    def _collect_poses(self, directory, ready, rows):
        result = {}
        for i in ready:
            path = os.path.join(directory, "out", f"l{i}_out.pdbqt")
            if not os.path.exists(path):
                continue
            template = Chem.MolFromMolFile(os.path.join(directory, f"l{i}.sdf"), removeHs=False, sanitize=True)
            mols = poses_to_mols(template, os.path.join(directory, f"l{i}.pdbqt"), read_poses(path)[:self.settings.num_modes])
            if mols:
                result[i] = mols
                rows[i]["unidock_affinity"] = float(mols[0].GetProp("unidock_affinity"))
        return result
