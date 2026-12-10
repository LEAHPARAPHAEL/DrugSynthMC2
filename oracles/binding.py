"""Binding oracle: Uni-Dock docking of a batch, GenScore on the first poses (the route benchmarked on HER2:
AUROC about 0.78 on known binders against matched decoys, +-0.05 run to run; 0.2-0.5 s docking per molecule)."""

import logging
import os
import shutil
import tempfile

import numpy as np
from rdkit import Chem

from oracles.base import Oracle, OracleError
from oracles.genscore import GenscoreClient
from oracles.ligand_prep import prepare_ligands
from oracles.poses import poses_to_mols, read_poses
from oracles.unidock import UniDock
from preprocessing.prepare_receptors import POCKET_CUTOFF
from scoring.vina import receptor_path

logger = logging.getLogger(__name__)


def pocket_path(receptor):
    """The GenScore pocket file written next to a receptor by `preprocessing.prepare_receptors`."""
    return os.path.splitext(receptor)[0] + "_pocket.pdb"


class UnidockGenscoreOracle(Oracle):
    name = "unidock_genscore"

    def __init__(self, protein, config, genscore=None):
        """`genscore` replaces the worker client (tests)."""
        super().__init__()
        self.settings = sg = config.oracle.unidock_genscore
        receptor = receptor_path(protein, config)
        box = os.path.join(config.paths.proteins_dir, protein, f"{protein}_box.txt")
        self.pocket = pocket_path(receptor)
        for what, path in (("box file", box), ("GenScore pocket file (python -m preprocessing.prepare_receptors writes it)", self.pocket)):
            if not os.path.exists(path):
                raise OracleError(f"{what} not found: {path}")
        self.dock = UniDock(sg, receptor, box)
        self.dock.check()
        self.genscore = genscore or GenscoreClient.from_settings(sg)
        self.columns = ("unidock_affinity", *(f"genscore_{m}" for m in sg.genscore_models), "genscore_mean",
                        *(("genscore_best",) if sg.score_poses > 1 else ()))

    def label(self, smiles):
        out = []
        for start in range(0, len(smiles), self.settings.batch_size):
            out.extend(self._label_batch(list(smiles[start:start + self.settings.batch_size])))
        return out

    def _label_batch(self, smiles):
        sg = self.settings
        directory = tempfile.mkdtemp(prefix="oracle_", dir=sg.work_dir or None)
        try:
            with self.timed("ligand preparation"):
                ready = prepare_ligands(smiles, directory, sg.conformer_seed, sg.prep_workers)
            rows = [{} for _ in smiles]
            if not ready:
                return rows
            names = [f"l{i}" for i in ready]
            with self.timed("docking"):
                crashed = self.dock.dock_robust(directory, names)
                out = os.path.join(directory, "out")
            if len(names) > 1 and len(crashed) == len(names):
                raise OracleError(f"Uni-Dock crashed on every ligand of a batch of {len(names)}: see {directory}/unidock.log")
            poses = self._collect_poses(directory, out, ready, rows)
            if poses:
                with self.timed("genscore"):
                    self._score_poses(directory, poses, rows)
            logger.info("Labelled %d of %d molecules (%d docked)", sum(1 for r in rows if r), len(smiles), len(poses))
            return rows
        finally:
            if not sg.keep_files:
                shutil.rmtree(directory, ignore_errors=True)

    def _collect_poses(self, directory, out, ready, rows):
        """{molecule index: [pose molecules]}; the Uni-Dock affinity of the first pose goes into the row."""
        result = {}
        for i in ready:
            path = os.path.join(out, f"l{i}_out.pdbqt")
            if not os.path.exists(path):
                continue
            template = Chem.MolFromMolFile(os.path.join(directory, f"l{i}.sdf"), removeHs=False, sanitize=True)
            mols = poses_to_mols(template, os.path.join(directory, f"l{i}.pdbqt"), read_poses(path)[:self.settings.score_poses])
            if mols:
                result[i] = mols
                rows[i]["unidock_affinity"] = float(mols[0].GetProp("unidock_affinity"))
        return result

    def _score_poses(self, directory, poses, rows):
        sg = self.settings
        sdf = os.path.join(directory, "poses.sdf")
        writer = Chem.SDWriter(sdf)
        for i, mols in poses.items():
            for j, mol in enumerate(mols):
                mol.SetProp("_Name", f"{i}_{j}")
                writer.write(mol)
        writer.close()
        scores = self.genscore.score(self.pocket, sdf, sg.genscore_models, POCKET_CUTOFF)
        for i, mols in poses.items():
            per_pose = []                                    # mean over the models, for every pose
            for j in range(len(mols)):
                values = [scores[m].get(f"{i}_{j}") for m in sg.genscore_models]
                if any(v is None for v in values):
                    break
                per_pose.append(float(np.mean(values)))
                if j == 0:
                    rows[i].update({f"genscore_{m}": v for m, v in zip(sg.genscore_models, values)})
            if per_pose:
                rows[i]["genscore_mean"] = per_pose[0]
                if sg.score_poses > 1:
                    rows[i]["genscore_best"] = max(per_pose)

    def close(self):
        if isinstance(self.genscore, GenscoreClient):
            self.genscore.close()
