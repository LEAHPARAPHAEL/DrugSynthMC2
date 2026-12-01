import logging
from aizynthfinder.aizynthfinder import AiZynthFinder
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

logger = logging.getLogger(__name__)

_finder = None

# Per-process memoization of synthesis_score() by SMILES string. NMCS/
# lazy-NMCS/NRPA routinely re-evaluate the same candidate molecule across
# sibling playouts, and each miss costs a full capped AiZynthFinder
# tree-search, so a repeat lookup is worth skipping entirely. Only
# successful computations are cached; FAILED_SYNTHESIS_SCORE is not, so a
# transient error (e.g. a flaky AiZynthFinder call) can still succeed on
# a later retry instead of being poisoned forever.
_score_cache = {}


def _get_finder():
    """
    Lazily create and cache ONE AiZynthFinder instance per process.

    Loads the expansion-policy model + stock file from disk once;
    every subsequent synthesis_score() call in this process reuses
    this same instance instead of reloading anything.
    """

    global _finder

    if _finder is not None:
        return _finder

    if not AIZYNTH_STOCK_NAME or not AIZYNTH_POLICY_NAME:
        raise RuntimeError(
            "DSMC_AIZYNTH_STOCK and DSMC_AIZYNTH_POLICY must both be set "
            "to the stock/policy names declared in "
            f"{AIZYNTH_CONFIG_PATH} before synthesis_score() can run."
        )

    logger.info(
        f"Loading AiZynthFinder (config={AIZYNTH_CONFIG_PATH}, "
        f"stock={AIZYNTH_STOCK_NAME}, policy={AIZYNTH_POLICY_NAME}) "
        "- once per process"
    )

    finder = AiZynthFinder(configfile=AIZYNTH_CONFIG_PATH)

    finder.stock.select(AIZYNTH_STOCK_NAME)
    finder.expansion_policy.select(AIZYNTH_POLICY_NAME)

    # Verified against aizynthfinder==4.4.1; re-check these attribute
    # paths and extract_statistics()'s is_solved/top_score keys below if
    # upgrading to a different aizynthfinder version.
    finder.config.search.iteration_limit = AIZYNTH_ITERATION_LIMIT
    finder.config.search.max_transforms = AIZYNTH_MAX_TRANSFORMS
    finder.config.search.time_limit = AIZYNTH_TIME_LIMIT

    _finder = finder

    return _finder


def synthesis_score(smiles_str):
    """
    Run a capped AiZynthFinder search for smiles_str and return a
    scalar where LOWER = more synthesizable, matching the direction
    State.kd_score() already uses for docking affinity.
    """

    if smiles_str in _score_cache:
        return _score_cache[smiles_str]

    try:
        finder = _get_finder()

        finder.target_smiles = smiles_str

        finder.tree_search()
        finder.build_routes()

        stats = finder.extract_statistics()

    except Exception as e:
        logger.error(f"SYNTHESIS CHECK ERROR: {type(e).__name__}: {e}")
        return FAILED_SYNTHESIS_SCORE

    if not stats.get("is_solved", False):
        score = UNSOLVED_SYNTHESIS_SCORE
    else:
        score = max(0.0, 1.0 - stats.get("top_score", 0.0))

    _score_cache[smiles_str] = score
    return score
