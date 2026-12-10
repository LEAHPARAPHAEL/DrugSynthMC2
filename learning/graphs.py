"""Molecular graphs for the graph network (torch_geometric `Data`): one-hot atom and bond features."""

import torch
from rdkit import Chem

from utils.smiles_utils import parse_smiles

ATOMS = [6, 7, 8, 9, 16, 17]                        # C N O F S Cl (the search's atoms); any other element -> "other"
HYBRID = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def _one_hot(value, choices):
    return [float(value == c) for c in choices] + [float(value not in choices)]


def atom_features(atom):
    return (_one_hot(atom.GetAtomicNum(), ATOMS) + _one_hot(atom.GetDegree(), [1, 2, 3, 4]) + _one_hot(atom.GetFormalCharge(), [-1, 0, 1])
            + _one_hot(atom.GetHybridization(), HYBRID) + _one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3])
            + [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() / 100.0])


def bond_features(bond):
    return _one_hot(bond.GetBondType(), BONDS) + [float(bond.GetIsConjugated()), float(bond.IsInRing())]


N_BOND_FEATURES = len(BONDS) + 3


def molecule_graph(smiles):
    """torch_geometric `Data` (x, edge_index, edge_attr) of a SMILES, None when RDKit rejects it."""
    from torch_geometric.data import Data

    mol = parse_smiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edges, attrs = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b)
        edges += [[i, j], [j, i]]
        attrs += [f, f]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(attrs, dtype=torch.float) if attrs else torch.zeros((0, N_BOND_FEATURES))
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
