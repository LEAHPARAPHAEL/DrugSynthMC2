"""Shared CLI argument wiring for DSMC's entry-point scripts.

Every flag here defaults to None so SearchConfig.from_sources() can tell
"not passed on the command line" apart from "explicitly set to a falsy
value", and let a --config YAML file's value win when a flag is omitted.

Example (one scorer per NMCS level):
    python -m main.run_search --algorithm nmcs --level 3 --level1 vina --level2 aizynthfinder --level3 lipinski
"""

import argparse

from settings.constants import (
    DEFAULT_RUN,
    DEFAULT_SEARCH_DEPTH,
    MAX_LEVEL_FLAGS,
    RESULT_MODES,
    RUN_ENV_VAR,
    SCORE_CACHE_DIR,
    SEARCH_ALGORITHMS,
    TIE_BREAKS,
)
from scoring.registry import SCORER_NAMES


def add_search_args(parser: argparse.ArgumentParser, with_config: bool = True) -> None:
    """Flags shared by run_search.py and compare_methods.py."""
    if with_config:
        parser.add_argument(
            "--config",
            help="Path to a YAML file giving the SearchConfig values (CLI flags override it)"
        )
    parser.add_argument("--protein", default=None, help="Target protein identifier (default: ar)")
    parser.add_argument(
        "--algorithm", choices=list(SEARCH_ALGORITHMS), default=None,
        help="Search algorithm (default: nmcs)"
    )
    parser.add_argument(
        "--level", type=int, default=None,
        help="Search level / depth (default: 4)"
    )
    parser.add_argument(
        "--run", type=int, default=None,
        help=f"Run number; defaults to the {RUN_ENV_VAR} env var, then {DEFAULT_RUN}"
    )
    parser.add_argument(
        "--search-depth", type=int, default=None, dest="search_depth",
        help=f"Vina-GPU search depth (default: {DEFAULT_SEARCH_DEPTH})"
    )
    parser.add_argument(
        "--heuristic-weight", type=float, default=None, dest="heuristic_weight",
        help="Weight applied to the move heuristic during playout (default: 1.0)"
    )
    parser.add_argument(
        "--persistent-cache", action=argparse.BooleanOptionalAction, default=None, dest="persistent_cache",
        help="Share docking / retrosynthesis scores between processes and runs through JSONL files "
             f"in the directory $DSMC_SCORE_CACHE_DIR (default: {SCORE_CACHE_DIR}); off by default"
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Worker processes of the shared pool (leaf scoring, --pool-estimates, --parallel-level, "
             "--nrpa-batch); 1 = no pool. Default: the CPU count"
    )
    parser.add_argument(
        "--timeout", type=float, default=None,
        help="Per-molecule search timeout in seconds (0 = no timeout; default: 0)"
    )

    nmcs = parser.add_argument_group(
        "nmcs only",
        "One scorer per level: --level N is the depth, --level1 .. --levelN name the scorer "
        "of single levels. Level 1 defaults to lipinski; a level without a flag uses the "
        "scorer of the level below."
    )
    for lvl in range(1, MAX_LEVEL_FLAGS + 1):
        nmcs.add_argument(
            f"--level{lvl}", choices=list(SCORER_NAMES), default=None, dest=f"level_scorer_{lvl}",
            metavar="SCORER", help=f"Scorer of level {lvl} ({', '.join(SCORER_NAMES)})"
        )
    nmcs.add_argument(
        "--width", type=int, default=None,
        help="Candidate moves sampled per node (with replacement); 0 = every legal move (default: 0)"
    )
    nmcs.add_argument(
        "--prune-ratio", type=float, default=None, dest="prune_ratio",
        help="Turn lazy pruning on: a level>=2 candidate whose estimate is below "
             "mean + (max - mean) * ratio is not searched deeper (default: pruning off)"
    )
    nmcs.add_argument(
        "--prune-playouts", type=int, default=None, dest="prune_playouts",
        help="Playouts averaged into a candidate's estimate; 0 = score the unfinished "
             "state (needs --prune-ratio; default: 1)"
    )
    nmcs.add_argument(
        "--prune-window", type=int, default=None, dest="prune_window",
        help="Moving-average window of the mean used by the threshold (recent estimates weigh more); 0 = cumulative "
             "(needs --prune-ratio; default: 0)"
    )
    nmcs.add_argument(
        "--tie-break", choices=list(TIE_BREAKS), default=None, dest="tie_break",
        help="How equal candidate scores are ordered: none = keep the first, "
             "lipinski = higher Lipinskiness wins (default: none)"
    )
    nmcs.add_argument(
        "--result", choices=list(RESULT_MODES), default=None,
        help="best-terminal = best molecule seen anywhere by the top-level scorer; "
             "frame-best = what the top-level frame ended with (default: best-terminal)"
    )
    nmcs.add_argument(
        "--pool-estimates", action=argparse.BooleanOptionalAction, default=None, dest="pool_estimates",
        help="Opt-in variant: run the pruning estimate playouts of a node's candidates in the worker "
             "pool (needs --prune-ratio and --prune-playouts >= 1; default: off)"
    )
    nmcs.add_argument(
        "--parallel-level", type=int, default=None, dest="parallel_level",
        help="Opt-in variant: run the level-K sub-searches of a level K+1 node concurrently in the "
             "worker pool (K = this value; 0 = off, default)"
    )
    nmcs.add_argument(
        "--best-secondary-scorer", choices=list(SCORER_NAMES), default=None, dest="best_secondary_scorer",
        metavar="SCORER", help="Scorer breaking ties of --result best-terminal (default: the level-1 scorer)"
    )

    nrpa = parser.add_argument_group("nrpa only")
    nrpa.add_argument(
        "--scorer", choices=list(SCORER_NAMES), default=None,
        help="Objective NRPA optimises (default: vina; Lipinskiness breaks ties)"
    )
    nrpa.add_argument(
        "--nrpa-batch", type=int, default=None, dest="nrpa_batch",
        help="Opt-in variant: playouts run in the worker pool per batch at level 1, all with the "
             "policy of the batch start (1 = the original serial algorithm, default)"
    )


def search_overrides(args) -> dict:
    """The parsed flags as SearchConfig.from_sources() cli_overrides."""
    level_scorers = {
        lvl: getattr(args, f"level_scorer_{lvl}")
        for lvl in range(1, MAX_LEVEL_FLAGS + 1)
        if getattr(args, f"level_scorer_{lvl}") is not None
    }
    overrides = {
        name: getattr(args, name, None)
        for name in (
            "protein", "algorithm", "level", "run", "search_depth", "heuristic_weight", "timeout",
            "width", "prune_ratio", "prune_playouts", "prune_window", "tie_break", "result",
            "best_secondary_scorer", "scorer", "pool_estimates", "parallel_level", "nrpa_batch",
            "persistent_cache", "workers",
        )
    }
    overrides["level_scorers"] = level_scorers
    return overrides
