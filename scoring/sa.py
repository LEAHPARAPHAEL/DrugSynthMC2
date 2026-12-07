"""RDKit synthetic accessibility score (Ertl & Schuffenhauer 2009; lower = easier to make)."""

import logging
import os
import sys

from scoring.base import FAILED_SYNTHESIS_SCORE, Scorer
from utils.smiles_utils import parse_smiles

logger = logging.getLogger(__name__)

_sascorer = None


def _module():
    """RDKit's contributed `sascorer` (it ships in RDKit's Contrib folder, which is not a package)."""
    global _sascorer
    if _sascorer is None:
        from rdkit.Chem import RDConfig

        folder = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if folder not in sys.path:
            sys.path.append(folder)
        import sascorer

        _sascorer = sascorer
    return _sascorer


class SAScorer(Scorer):
    """The SA score of the molecule, 1 (easy) to 10 (hard): fragment contributions of common ECFP4 fragments
    learned from PubChem plus a complexity penalty (size, rings, stereo centres, macrocycles). About 1 ms per
    molecule, no model to load beyond a 3 MB fragment table. A SMILES RDKit rejects scores 1000.0 (a failure).
    Measured on generator molecules (evaluation/surrogates/CLAUDE.md): it predicts what AiZynthFinder
    leaves unsolved much better than DeepSA does (AUROC 0.94)."""

    name = "sa_score"
    maximize = False
    cheap = True
    parallel_safe = True
    failure_value = FAILED_SYNTHESIS_SCORE
    unit_range = (10.0, 1.0)

    def score(self, state) -> float:
        try:
            mol = parse_smiles(state.to_smiles())
            if mol is None:
                return FAILED_SYNTHESIS_SCORE
            return float(_module().calculateScore(mol))
        except Exception:
            logger.exception("SA score failed")
            return FAILED_SYNTHESIS_SCORE
