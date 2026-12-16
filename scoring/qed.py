"""RDKit QED, the quantitative estimate of drug-likeness (Bickerton et al. 2012; 0 poor .. 1 drug-like)."""

import logging

from scoring.base import CHEAP, Scorer
from utils.smiles_utils import parse_smiles

logger = logging.getLogger(__name__)

FAILED_QED_SCORE = -1.0      # below every real value (those are in [0, 1])


def qed_value(smiles):
    """The QED of a SMILES, None when RDKit rejects it or the calculation fails."""
    try:
        mol = parse_smiles(smiles)
        if mol is None:
            return None
        from rdkit.Chem import QED

        return float(QED.qed(mol))
    except Exception:
        logger.exception("QED failed")
        return None


class QedScorer(Scorer):
    """QED of the molecule: a weighted geometric mean of desirabilities of molecular weight, logP, H-bond donors and
    acceptors, polar surface area, rotatable bonds, aromatic rings and structural alerts. About 0.7 ms per molecule,
    `CHEAP`, maximised. A SMILES RDKit rejects fails (-1.0). Not a synthesizability measure: on the 599 generator
    molecules with AiZynthFinder labels its AUROC for "unsolved" is 0.66 (SA score 0.94), mostly through size (QED
    correlates -0.71 with heavy atoms), so it acts as a soft size penalty."""

    name = "qed"
    maximize = True
    kind = CHEAP
    failure_value = FAILED_QED_SCORE
    unit_range = (0.0, 1.0)

    def score(self, state) -> float:
        value = qed_value(state.to_smiles())
        return FAILED_QED_SCORE if value is None else value
