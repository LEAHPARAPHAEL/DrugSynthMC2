"""Lipinskiness: a cheap, RDKit-based drug-likeness score (higher = better)."""

import logging

from rdkit import Chem
from rdkit.Chem import Lipinski

from game.rules import NUMBERS
from scoring.base import Scorer
from utils.smiles_utils import parse_smiles

logger = logging.getLogger(__name__)

INVALID_LIPINSKI_SCORE = -2.0


def lipinski_rules_1_to_7(n_hbond_donor, n_hbond_acceptor, molecular_weight, n_atoms, n_rigid_bonds, n_rings):
    """The 7 Lipinski sub-scores (max 0 or 1 each, see comments)."""

    score = 0
    score += -max(n_hbond_donor - 5.0, 0.0) / 5.0 # highest score (when n_hbond_donor < 5) is 0.0
    score += -max(n_hbond_acceptor - 10.0, 0.0) / 10.0 # highest score (when n_hbond_accptor < 10) is 0.0
    score += -max(molecular_weight - 800.0, 0.0) / 800.0 # highest score (when molecular_weight < 800) is 0.0
    score += min(n_atoms, 30.0) / 30.0 # highest score = 1 (when n_atoms > 30)
    score += -max(n_atoms - 70.0, 0.0) / 70.0 # highest score = 0 (when n_atoms < 70)
    score += min(n_rigid_bonds, n_atoms / 6.0) / (n_atoms / 6.0)
    score += -max(n_rings - 5.0, 0.0) / 5.0
    return score


class LipinskiScorer(Scorer):
    """Lipinskiness of a state: the 7 sub-scores of `lipinski_rules_1_to_7`
    plus two optional ratio terms that steer the molecule towards a target O:C
    and N:C atom ratio (each <= 0, zero when the ratio is within 0.1 of its
    target). Returns -2.0 if the SMILES is invalid.

    `o_to_c_target` / `n_to_c_target` are None when the ratio term is off.
    """

    name = "lipinski"
    maximize = True
    cheap = True
    parallel_safe = True
    unit_range = (0.0, 2.0)                          # the best possible value is 2.0 (-2.0 = invalid molecule)

    def __init__(self, o_to_c_target=None, n_to_c_target=None):
        self.o_to_c_target = o_to_c_target
        self.n_to_c_target = n_to_c_target

    def cache_key_params(self):
        return (self.o_to_c_target, self.n_to_c_target)

    def score(self, state) -> float:
        if not getattr(state, "nesting_cycle_to_close", True):     # (the token game's stack of open branches)
            return INVALID_LIPINSKI_SCORE
        smile = state.to_smiles()
        # Generator states are always valid molecules (game/CLAUDE.md: every state can be
        # finished, a terminal state is complete). The old generator ended in dead ends
        # with a ring or branch still open, e.g. "C1C(N=NC2(SC"; parse_smiles returns None
        # for such a SMILES (quietly), handled below, so hand-built states stay safe.
        mol = parse_smiles(smile)
        if mol is None:
            return INVALID_LIPINSKI_SCORE
        mol = Chem.rdmolops.AddHs(mol)
        n_hbond_donor = Lipinski.NumHDonors(mol)
        n_hbond_acceptor = Lipinski.NumHAcceptors(mol)
        n_atoms = Chem.rdMolDescriptors.CalcNumAtoms(mol)
        molecular_weight = Chem.rdMolDescriptors.CalcExactMolWt(mol)
        carbon_count, nitrogen_count, oxygen_count = state.atom_counts()
        n_rigid_bonds = 0
        n_rings = 0
        if hasattr(state, "rigid_bond_and_ring_counts"):          # the graph generator has no tokens
            n_rigid_bonds, n_rings = state.rigid_bond_and_ring_counts()
        else:
            for token in state.tokens:
                if token in ('=', '#'):
                    n_rigid_bonds += 1
                if token in NUMBERS:
                    n_rings += 0.5
        total = lipinski_rules_1_to_7(
            n_hbond_donor, n_hbond_acceptor, molecular_weight, n_atoms, n_rigid_bonds, n_rings
        )
        # Ratio terms are skipped when there is no carbon (ratio undefined).
        if self.n_to_c_target is not None and carbon_count > 0:
            n_to_c = nitrogen_count / carbon_count
            total += -max(abs(self.n_to_c_target - n_to_c) - 0.1, 0.0)
        if self.o_to_c_target is not None and carbon_count > 0:
            o_to_c = oxygen_count / carbon_count
            total += -max(abs(self.o_to_c_target - o_to_c) - 0.1, 0.0)
        return total
