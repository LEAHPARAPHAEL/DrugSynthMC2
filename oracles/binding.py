"""Binding oracles: a docking ENGINE (Uni-Dock or GNINA) on a batch of ligands, optionally with GenScore on its poses.

The kinds `unidock`, `unidock_genscore`, `gnina`, `gnina_genscore` (and, for Uni-Dock poses, `unidock_cnn`,
`unidock_genscore_cnn`) are this one class with another engine and `genscore` / `cnn` on or off. Per batch of `oracle.batch_size` molecules: RDKit ligand preparation, the engine's docking calls,
GenScore on the first `genscore.score_poses` poses (a worker in its own Python environment), one label row per molecule.
Benchmarked on HER2 (AUROC of known binders against matched decoys, +-0.05 run to run): Uni-Dock + GenScore about 0.78
(0.2-0.5 s docking per molecule), GNINA CNN affinity about 0.82-0.86 (about 9 s per molecule on this machine), the CNN
rescoring of Uni-Dock poses 0.80-0.81 at about 0.05-0.09 s per molecule (2026-12-13).
"""

import logging
import os
import shutil
import tempfile

import numpy as np
from rdkit import Chem

from oracles.base import Oracle, OracleError
from oracles.genscore import GenscoreClient
from oracles.gnina import Gnina, GninaRescorer, gnina_receptor
from oracles.ligand_prep import prepare_ligands
from oracles.unidock import UniDock
from preprocessing.prepare_receptors import POCKET_CUTOFF
from scoring.vina import receptor_path

logger = logging.getLogger(__name__)

ENGINES = {"unidock": UniDock, "gnina": Gnina}


def pocket_path(receptor):
    """The GenScore pocket file written next to a receptor by `preprocessing.prepare_receptors`."""
    return os.path.splitext(receptor)[0] + "_pocket.pdb"


def genscore_columns(prefix, settings):
    return (*(f"{prefix}genscore_{m}" for m in settings.models), f"{prefix}genscore_mean",
            *((f"{prefix}genscore_best",) if settings.score_poses > 1 else ()))


class BindingOracle(Oracle):
    def __init__(self, protein, config, engine, genscore=False, client=None, cnn=False):
        """`engine`: "unidock" | "gnina"; `genscore`: also score the poses; `cnn`: also rescore the first pose with GNINA's CNN
        (only for Uni-Dock poses: GNINA's own docking already writes its CNN columns); `client` replaces the GenScore worker client (tests)."""
        super().__init__()
        if cnn and engine != "unidock":
            raise OracleError("CNN rescoring is for Uni-Dock poses; the gnina engine writes the CNN columns itself")
        self.settings = config.oracle
        self.name = engine + ("_genscore" if genscore else "") + ("_cnn" if cnn else "")
        receptor = receptor_path(protein, config)
        box = os.path.join(config.paths.proteins_dir, protein, f"{protein}_box.txt")
        if not os.path.exists(box):
            raise OracleError(f"box file not found: {box}")
        self.engine = ENGINES[engine](getattr(config.oracle, engine), config.oracle.timeout, receptor, box)
        self.engine.check()
        self.genscore, self.client, self.pocket, self.rescorer = config.oracle.genscore, None, None, None
        self.columns = tuple(self.engine.columns)
        if genscore:
            if self.genscore.score_poses > self.engine.max_poses:
                raise OracleError(f"oracle.genscore.score_poses ({self.genscore.score_poses}) exceeds the engine's number of poses ({self.engine.max_poses})")
            self.pocket = pocket_path(receptor)
            if not os.path.exists(self.pocket):
                raise OracleError(f"GenScore pocket file not found: {self.pocket} (python -m preprocessing.prepare_receptors writes it)")
            self.client = client or GenscoreClient.from_settings(self.genscore, config.oracle.timeout)
            self.columns += genscore_columns(self.engine.genscore_prefix, self.genscore)
        if cnn:
            self.rescorer = GninaRescorer(config.oracle.gnina, config.oracle.timeout, receptor, f"{engine}_")
            self.rescorer.check()
            self.columns += self.rescorer.columns

    def label(self, smiles):
        out = []
        size = self.settings.batch_size
        for start in range(0, len(smiles), size):
            out.extend(self._label_batch(list(smiles[start:start + size])))
        return out

    def _label_batch(self, smiles):
        s = self.settings
        directory = tempfile.mkdtemp(prefix="oracle_", dir=s.work_dir or None)
        try:
            with self.timed("ligand preparation"):
                ready = prepare_ligands(smiles, directory, s.conformer_seed, s.prep_workers)
            rows = [{} for _ in smiles]
            if not ready:
                return rows
            poses = self.engine.run(directory, smiles, ready, rows, self.timed)
            if poses and self.client is not None:
                with self.timed("genscore"):
                    self._score_poses(directory, poses, rows)
            if poses and self.rescorer is not None:
                with self.timed("cnn rescoring"):
                    self.rescorer.score(directory, poses, rows)
            logger.info("%s: labelled %d of %d molecules (%d docked)", self.name, sum(1 for r in rows if r), len(smiles), len(poses))
            return rows
        finally:
            if not s.keep_files:
                shutil.rmtree(directory, ignore_errors=True)

    def _score_poses(self, directory, poses, rows):
        gs, prefix = self.genscore, self.engine.genscore_prefix
        sdf = os.path.join(directory, "poses.sdf")
        writer = Chem.SDWriter(sdf)
        for i, mols in poses.items():
            for j, mol in enumerate(mols[:gs.score_poses]):
                mol.SetProp("_Name", f"{i}_{j}")
                writer.write(mol)
        writer.close()
        scores = self.client.score(self.pocket, sdf, gs.models, POCKET_CUTOFF)
        for i, mols in poses.items():
            per_pose = []                                    # mean over the models, for every pose
            for j in range(min(len(mols), gs.score_poses)):
                values = [scores[m].get(f"{i}_{j}") for m in gs.models]
                if any(v is None for v in values):
                    break
                per_pose.append(float(np.mean(values)))
                if j == 0:
                    rows[i].update({f"{prefix}genscore_{m}": v for m, v in zip(gs.models, values)})
            if per_pose:
                rows[i][f"{prefix}genscore_mean"] = per_pose[0]
                if gs.score_poses > 1:
                    rows[i][f"{prefix}genscore_best"] = max(per_pose)

    def close(self):
        if isinstance(self.client, GenscoreClient):
            self.client.close()
