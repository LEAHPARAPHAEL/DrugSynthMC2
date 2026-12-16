"""Diversity of a set of molecules (the campaign's per-round diversity report): fingerprint diversity, scaffolds, novelty."""
import random
from collections import Counter

import numpy as np


def _fingerprints(smiles):
    from rdkit import Chem, DataStructs, RDLogger  # noqa: F401
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [m for m in (Chem.MolFromSmiles(s) for s in smiles) if m is not None]
    return mols, [generator.GetFingerprint(m) for m in mols]


def _scaffolds(mols):
    from rdkit.Chem.Scaffolds import MurckoScaffold

    return [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]


def set_diversity(smiles, sample=400, seed=0, reference=(), reference_sample=2000):
    """{internal, nn, scaffolds, top_scaffold_share, novelty} of `smiles` (at most `sample` random ones are used):
    `internal` = 1 - mean pairwise ECFP4 Tanimoto similarity, `nn` = mean similarity to the nearest other molecule, `scaffolds` =
    distinct Murcko scaffolds per molecule, `top_scaffold_share` = share of the most common scaffold, `novelty` = 1 - mean similarity
    to the nearest of `reference` (a sample of at most `reference_sample`; None without a reference). {} below 3 molecules."""
    from rdkit import DataStructs

    rng = random.Random(seed)
    smiles = list(smiles)
    if len(smiles) > sample:
        smiles = rng.sample(smiles, sample)
    mols, fps = _fingerprints(smiles)
    if len(fps) < 3:
        return {}
    pair, nearest = [], []
    for i, fp in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, fps)
        pair.extend(sims[i + 1:])
        sims[i] = -1.0
        nearest.append(max(sims))
    scaffolds = Counter(_scaffolds(mols))
    out = {"internal": 1.0 - float(np.mean(pair)), "nn": float(np.mean(nearest)), "scaffolds": len(scaffolds) / len(mols),
           "top_scaffold_share": max(scaffolds.values()) / len(mols), "novelty": None}
    reference = list(reference)
    if reference:
        if len(reference) > reference_sample:
            reference = rng.sample(reference, reference_sample)
        _, ref_fps = _fingerprints(reference)
        if ref_fps:
            out["novelty"] = 1.0 - float(np.mean([max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps)) for fp in fps]))
    return out
