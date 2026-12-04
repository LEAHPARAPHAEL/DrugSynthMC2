"""AiZynthFinder retrosynthesis score (lower = more synthesizable).

Self-contained, like the other scorers: the AiZynthFinder instance and the tree-search
call live in this file (there is no separate synthesis module).
"""

import logging

from dsmc.constants import (
    AIZYNTH_CONFIG_PATH,
    AIZYNTH_ITERATION_LIMIT,
    AIZYNTH_MAX_TRANSFORMS,
    AIZYNTH_POLICY_NAME,
    AIZYNTH_STOCK_NAME,
    AIZYNTH_TIME_LIMIT,
    FAILED_SYNTHESIS_SCORE,
    UNSOLVED_SYNTHESIS_SCORE,
)
from dsmc.scoring.base import Scorer

logger = logging.getLogger(__name__)

# ONE AiZynthFinder per process, shared by every AiZynthScorer instance: scorers are
# rebuilt for each molecule and the models/stock take long to load, so the instance
# cannot live on the scorer (which also has to stay picklable for the worker pool).
_finder = None


def _get_finder():
    """Create (once per process) and return the AiZynthFinder instance."""
    global _finder

    if _finder is not None:
        return _finder

    if not AIZYNTH_STOCK_NAME or not AIZYNTH_POLICY_NAME:
        raise RuntimeError(
            "DSMC_AIZYNTH_STOCK and DSMC_AIZYNTH_POLICY must both be set "
            "to the stock/policy names declared in "
            f"{AIZYNTH_CONFIG_PATH} before the aizynthfinder scorer can run."
        )

    logger.info(
        f"Loading AiZynthFinder (config={AIZYNTH_CONFIG_PATH}, "
        f"stock={AIZYNTH_STOCK_NAME}, policy={AIZYNTH_POLICY_NAME}) "
        "- once per process"
    )

    # Imported here so that importing this module (and anything that only needs the
    # other scorers) does not require aizynthfinder.
    from aizynthfinder.aizynthfinder import AiZynthFinder

    finder = AiZynthFinder(configfile=AIZYNTH_CONFIG_PATH)
    finder.stock.select(AIZYNTH_STOCK_NAME)
    finder.expansion_policy.select(AIZYNTH_POLICY_NAME)

    # Verified against aizynthfinder==4.4.1; re-check these attribute paths and the
    # extract_statistics() keys used in AiZynthScorer.score() when upgrading.
    finder.config.search.iteration_limit = AIZYNTH_ITERATION_LIMIT
    finder.config.search.max_transforms = AIZYNTH_MAX_TRANSFORMS
    finder.config.search.time_limit = AIZYNTH_TIME_LIMIT

    _finder = finder
    return _finder


class AiZynthScorer(Scorer):
    """Solved route: `1 - top_score` (0 is best); unsolved: 1.0; error: 1000.0."""

    name = "aizynthfinder"
    maximize = False
    cheap = False
    parallel_safe = True  # one AiZynthFinder instance per process
    failure_value = FAILED_SYNTHESIS_SCORE

    def cache_key_params(self):
        return (
            AIZYNTH_CONFIG_PATH,
            AIZYNTH_STOCK_NAME,
            AIZYNTH_POLICY_NAME,
            AIZYNTH_ITERATION_LIMIT,
            AIZYNTH_MAX_TRANSFORMS,
            AIZYNTH_TIME_LIMIT,
        )

    def score(self, state) -> float:
        try:
            finder = _get_finder()
            finder.target_smiles = state.to_smiles()
            finder.tree_search()
            finder.build_routes()
            stats = finder.extract_statistics()
        except Exception as e:
            logger.error(f"SYNTHESIS CHECK ERROR: {type(e).__name__}: {e}")
            return FAILED_SYNTHESIS_SCORE

        if not stats.get("is_solved", False):
            return UNSOLVED_SYNTHESIS_SCORE
        return max(0.0, 1.0 - stats.get("top_score", 0.0))
