"""Shared helpers for validating/canonicalizing a terminal search State's SMILES."""

from rdkit import Chem


def get_valid_smiles(state):
    """Return canonical RDKit SMILES for a terminal state, or None if invalid.

    Falls back to canonicalizing smile_to_smile(state.SMILE) by hand for
    State classes (e.g. smiles_gen.State) that don't define
    valid_final_smiles() directly.
    """
    if hasattr(state, "valid_final_smiles"):
        return state.valid_final_smiles()
    try:
        mol = Chem.MolFromSmiles(state.smile_to_smile(state.SMILE))
        return Chem.MolToSmiles(mol) if mol is not None else None
    except Exception:
        return None
