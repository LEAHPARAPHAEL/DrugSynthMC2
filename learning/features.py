"""Molecule features for the surrogate models: Morgan (ECFP) count fingerprints."""

import numpy as np

from utils.smiles_utils import parse_smiles

_generators = {}


def _generator(radius, n_bits):
    from rdkit.Chem import rdFingerprintGenerator

    key = (radius, n_bits)
    if key not in _generators:
        _generators[key] = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return _generators[key]


def featurize(smiles, radius, n_bits):
    """(X, valid): float32 count fingerprints, one row per SMILES, and a boolean mask of the SMILES RDKit accepts
    (the rows of the others are zero)."""
    gen = _generator(radius, n_bits)
    X = np.zeros((len(smiles), n_bits), dtype=np.float32)
    valid = np.zeros(len(smiles), dtype=bool)
    for i, s in enumerate(smiles):
        mol = parse_smiles(s)
        if mol is not None:
            X[i] = gen.GetCountFingerprintAsNumPy(mol)
            valid[i] = True
    return X, valid
