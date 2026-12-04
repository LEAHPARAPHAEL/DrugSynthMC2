"""Shared helpers for validating/canonicalizing a terminal search State's SMILES."""

from rdkit import Chem, rdBase


def parse_smiles(smiles):
    """RDKit molecule of `smiles`, or None when RDKit rejects it. Unlike a bare
    `Chem.MolFromSmiles`, a rejected SMILES does not print "SMILES Parse Error" to stderr:
    a state built by hand or by an older generator can be incomplete (see game/CLAUDE.md),
    and callers treat None as an ordinary invalid molecule."""
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles)


def get_valid_smiles(state):
    """Canonical RDKit SMILES of a terminal state, or None if RDKit rejects it."""
    try:
        mol = parse_smiles(state.to_smiles())
        return Chem.MolToSmiles(mol) if mol is not None else None
    except Exception:
        return None
