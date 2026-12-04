"""Shared helper for validating/canonicalizing a terminal search State's SMILES."""

from rdkit import Chem


def get_valid_smiles(state):
    """Canonical RDKit SMILES of a terminal state, or None if RDKit rejects it."""
    try:
        mol = Chem.MolFromSmiles(state.to_smiles())
        return Chem.MolToSmiles(mol) if mol is not None else None
    except Exception:
        return None
