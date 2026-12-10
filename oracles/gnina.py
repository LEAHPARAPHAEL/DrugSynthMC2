"""GNINA (Vina-type docking + a CNN rescoring): the docking engine of the kinds `gnina` / `gnina_genscore`.

One call docks a multi-molecule SDF and writes every pose of every ligand into one output SDF; a pose record carries the
ligand's name and the properties `minimizedAffinity` (Vina-type, kcal/mol), `CNNscore`, `CNNaffinity` and
`CNNaffinity_variance`. The first pose of a ligand (the one GNINA ranks first by `pose_sort_order`) is the label.
"""

import glob
import logging
import os
import subprocess

from rdkit import Chem, RDLogger

from oracles.base import OracleError, ToolCrash, run_robust
from oracles.unidock import read_box

logger = logging.getLogger(__name__)

# SD property of a GNINA pose -> label column
PROPERTIES = {"CNNaffinity": "gnina_cnn_affinity", "CNNscore": "gnina_cnn_score",
              "CNNaffinity_variance": "gnina_cnn_variance", "minimizedAffinity": "gnina_affinity"}


class Gnina:
    name = "GNINA"
    columns = tuple(PROPERTIES.values())
    genscore_prefix = "gnina_"                # GenScore columns after GNINA poses: gnina_genscore_*

    def __init__(self, settings, timeout, receptor, box_file):
        """`settings`: OracleConfig.gnina; `receptor`: the protein's receptor file (its `.pdb` twin is preferred, GNINA reads it better)."""
        self.settings, self.timeout = settings, timeout
        pdb = os.path.splitext(receptor)[0] + ".pdb"
        self.receptor = pdb if os.path.exists(pdb) else receptor
        self.box = read_box(box_file)
        self.binary = os.path.expanduser(settings.binary)

    @property
    def max_poses(self):
        return self.settings.num_modes

    def check(self):
        for what, path in (("GNINA binary (oracle.gnina.binary)", self.binary), ("receptor", self.receptor)):
            if not os.path.exists(path):
                raise OracleError(f"{what} not found: {path}")

    def command(self, ligands, out):
        sg = self.settings
        size = [s + 2 * sg.box_margin for s in self.box["size"]]
        cmd = [self.binary, "--receptor", self.receptor, "--ligand", ligands, "-o", out,
               *sum(([f"--center_{a}", str(c)] for a, c in zip("xyz", self.box["center"])), []),
               *sum(([f"--size_{a}", str(s)] for a, s in zip("xyz", size)), []),
               "--exhaustiveness", str(sg.exhaustiveness), "--num_modes", str(sg.num_modes), "--seed", str(sg.seed),
               "--cnn_scoring", sg.cnn_scoring, "--pose_sort_order", sg.pose_sort_order]
        if sg.cnn:
            cmd += ["--cnn", sg.cnn]
        if sg.cpu:
            cmd += ["--cpu", str(sg.cpu)]
        return cmd

    def dock(self, directory, names):
        """Dock `<directory>/<name>.sdf` for every name in one call; the poses go to `<directory>/gnina_<first name>.sdf`."""
        multi = os.path.join(directory, f"in_{names[0]}.sdf")
        out = os.path.join(directory, f"gnina_{names[0]}.sdf")
        writer = Chem.SDWriter(multi)
        for name in names:
            mol = Chem.MolFromMolFile(os.path.join(directory, name + ".sdf"), removeHs=False, sanitize=False)
            mol.SetProp("_Name", name)
            writer.write(mol)
        writer.close()
        try:
            done = subprocess.run(self.command(multi, out), capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise OracleError(f"GNINA timed out after {self.timeout:.0f} s on {len(names)} ligands")
        with open(os.path.join(directory, "gnina.log"), "a") as log:
            log.write(done.stdout + done.stderr)
        if done.returncode != 0:
            if os.path.exists(out):
                os.remove(out)                                   # a half-written file must not be read
            raise ToolCrash(f"GNINA failed ({done.returncode}): {(done.stderr or done.stdout)[-300:]}")
        return out

    def run(self, directory, smiles, ready, rows, timed):
        """Dock the ligands `ready` (indices into `smiles`) in calls of `dock_batch_size`; returns {index: [pose molecules]}
        and puts the columns of the first pose into `rows`."""
        names = [f"l{i}" for i in ready]
        size = self.settings.dock_batch_size
        crashed = []
        with timed("docking"):
            for k in range(0, len(names), size):
                crashed += run_robust(lambda part: self.dock(directory, part), names[k:k + size], "GNINA")
        if len(ready) > 1 and len(crashed) == len(ready):
            raise OracleError(f"GNINA crashed on every ligand of a batch of {len(ready)}: see {directory}/gnina.log")
        poses = {}
        for path in sorted(glob.glob(os.path.join(directory, "gnina_*.sdf"))):     # one file per successful call
            self._read(path, poses, rows)
        return poses

    def _read(self, path, poses, rows):
        RDLogger.DisableLog("rdApp.*")
        try:
            for mol in Chem.SDMolSupplier(path, removeHs=False, sanitize=True):
                if mol is None:
                    continue
                index = int(mol.GetProp("_Name")[1:])
                mols = poses.setdefault(index, [])
                if len(mols) >= self.settings.num_modes:
                    continue
                if not mols:                                       # the first pose is the label
                    rows[index].update({column: float(mol.GetProp(prop)) for prop, column in PROPERTIES.items() if mol.HasProp(prop)})
                mols.append(mol)
        finally:
            RDLogger.EnableLog("rdApp.*")
