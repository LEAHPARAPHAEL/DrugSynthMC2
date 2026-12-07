"""AiZynthFinder retrosynthesis score (lower = more synthesizable).

Self-contained, like the other scorers: the AiZynthFinder instance and the tree-search
call live in this file (there is no separate synthesis module).
"""

import logging

from scoring.base import FAILED_SYNTHESIS_SCORE, UNSOLVED_SYNTHESIS_SCORE, Scorer
from settings.config import active

logger = logging.getLogger(__name__)

# ONE AiZynthFinder per process (built from the active config's `aizynthfinder` section), shared by every AiZynthScorer instance: scorers are
# rebuilt for each molecule and the models/stock take long to load, so the instance
# cannot live on the scorer (which also has to stay picklable for the worker pool).
_finder = None


def _get_finder():
    """Create (once per process) and return the AiZynthFinder instance."""
    global _finder

    if _finder is not None:
        return _finder

    settings = active().aizynthfinder
    logger.info(
        f"Loading AiZynthFinder (config={settings.config_path}, "
        f"stock={settings.stock}, policy={settings.policy}) "
        "- once per process"
    )

    # Imported here so that importing this module (and anything that only needs the
    # other scorers) does not require aizynthfinder.
    from aizynthfinder.aizynthfinder import AiZynthFinder

    finder = AiZynthFinder(configfile=settings.config_path)
    finder.stock.select(settings.stock)
    finder.expansion_policy.select(settings.policy)

    # Verified against aizynthfinder==4.4.1; re-check these attribute paths and the
    # extract_statistics() keys used in AiZynthScorer.score() when upgrading.
    finder.config.search.iteration_limit = settings.iteration_limit
    finder.config.search.max_transforms = settings.max_transforms
    finder.config.search.time_limit = settings.time_limit

    _finder = finder
    return _finder


class AiZynthScorer(Scorer):
    """Solved route: `1 - top_score` (0 is best); unsolved: 1.0; error: 1000.0."""

    name = "aizynthfinder"
    maximize = False
    cheap = False
    parallel_safe = True  # one AiZynthFinder instance per process
    failure_value = FAILED_SYNTHESIS_SCORE
    unit_range = (UNSOLVED_SYNTHESIS_SCORE, 0.0)     # unsolved = 1.0 -> 0, a route with top score 1 -> 1

    def cache_key_params(self):
        settings = active().aizynthfinder
        return (
            settings.config_path,
            settings.stock,
            settings.policy,
            settings.iteration_limit,
            settings.max_transforms,
            settings.time_limit,
        )

    def score(self, state) -> float:
        smiles = state.to_smiles()
        # A SMILES RDKit cannot read is a plain failure: AiZynthFinder would only raise on it,
        # after the model loading in a fresh worker. The generator no longer produces such
        # states (game/CLAUDE.md); this guards states built by hand and future rule changes.
        from utils.smiles_utils import parse_smiles

        if parse_smiles(smiles) is None:
            logger.debug(f"AiZynthFinder: not a valid SMILES, not searched: {smiles}")
            return FAILED_SYNTHESIS_SCORE
        try:
            finder = _get_finder()
            finder.target_smiles = smiles
            finder.tree_search()
            finder.build_routes()
            stats = finder.extract_statistics()
        except Exception as e:
            logger.error(f"SYNTHESIS CHECK ERROR: {type(e).__name__}: {e}")
            return FAILED_SYNTHESIS_SCORE

        if not stats.get("is_solved", False):
            return UNSOLVED_SYNTHESIS_SCORE
        return max(0.0, 1.0 - stats.get("top_score", 0.0))
