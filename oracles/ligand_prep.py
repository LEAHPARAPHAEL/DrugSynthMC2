"""Ligand preparation for docking: SMILES -> 3D molecule with hydrogens -> PDBQT.

RDKit ETKDG + MMFF, neutral, as in the benchmark (ranking is as good as the search's scrub.py pipeline and 10 times
cheaper: 0.15 s per molecule, see the root CLAUDE.md, 2026-12-10), then `obabel` for the PDBQT format.
"""

import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

from rdkit import Chem
from rdkit.Chem import AllChem

from utils.smiles_utils import parse_smiles


def embed(smiles, seed=0):
    """3D molecule with hydrogens, or None when RDKit cannot parse or embed it. (ETKDG seeds 0 and 1 give the same conformer.)"""
    mol = parse_smiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    except Exception:
        pass                                   # keep the embedded geometry
    return mol


def prepare_one(args):
    """(smiles, seed, directory, name) -> True when `<name>.sdf` and `<name>.pdbqt` were written."""
    smiles, seed, directory, name = args
    mol = embed(smiles, seed)
    if mol is None:
        return False
    sdf, pdbqt = os.path.join(directory, name + ".sdf"), os.path.join(directory, name + ".pdbqt")
    writer = Chem.SDWriter(sdf)
    writer.write(mol)
    writer.close()
    done = subprocess.run(["obabel", "-isdf", sdf, "-opdbqt", "-O", pdbqt], capture_output=True)
    return done.returncode == 0 and os.path.exists(pdbqt) and os.path.getsize(pdbqt) > 0


def prepare_ligands(smiles, directory, seed=0, workers=1):
    """Write `l<i>.sdf` / `l<i>.pdbqt` into `directory` for every SMILES; returns the list of the indices that worked."""
    jobs = [(s, seed, directory, f"l{i}") for i, s in enumerate(smiles)]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as pool:
            ok = list(pool.map(prepare_one, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    else:
        ok = [prepare_one(j) for j in jobs]
    return [i for i, good in enumerate(ok) if good]
