"""Shared CLI argument wiring for DSMC's entry-point scripts.

Every flag here defaults to None so SearchConfig.from_sources() can tell
"not passed on the command line" apart from "explicitly set to a falsy
value", and let a --config YAML file's value win when a flag is omitted.
"""

import argparse

from dsmc.constants import (
    DEFAULT_RUN,
    DEFAULT_SEARCH_DEPTH,
    RUN_ENV_VAR,
    SEARCH_DEPTH_ENV_VAR,
    SEARCH_METHODS,
)


def add_search_args(parser: argparse.ArgumentParser) -> None:
    """Flags shared by run_search.py and compare_methods.py."""
    parser.add_argument(
        "--config",
        help="Path to a YAML file overriding the SearchConfig defaults below"
    )
    parser.add_argument(
        "--protein", default=None,
        help="Target protein identifier (default: ar)"
    )
    parser.add_argument(
        "--level", type=int, default=None,
        help="NMCS search level (default: 4)"
    )
    parser.add_argument(
        "--run", type=int, default=None,
        help=f"Run number; defaults to the {RUN_ENV_VAR} env var, then {DEFAULT_RUN}"
    )
    parser.add_argument(
        "--method",
        choices=list(SEARCH_METHODS),
        default=None,
        help="Search method to use (default: revnmcs)"
    )
    parser.add_argument(
        "--search-depth", type=int, default=None, dest="search_depth",
        help=f"Vina-GPU search depth; defaults to the {SEARCH_DEPTH_ENV_VAR} env var, then {DEFAULT_SEARCH_DEPTH}"
    )
    parser.add_argument(
        "--heuristic-w", type=float, default=None, dest="heuristic_w",
        help="Weight applied to the move heuristic during playout (default: 1.0)"
    )
    parser.add_argument(
        "--timeout", type=float, default=None,
        help="Per-molecule search timeout in seconds (0 = no timeout; default: 0)"
    )
    # lazy_nmcs_v3-specific; ignored by the other methods.
    parser.add_argument("--r", type=float, default=None, help="lazy_nmcs_v3 pruning ratio (default: 0.5)")
    parser.add_argument("--p", type=int, default=None, help="lazy_nmcs_v3 playouts per candidate (default: 1)")
    parser.add_argument(
        "--p-budget", type=int, default=None, dest="p_budget",
        help="lazy_nmcs_v3 candidate sample width; 0 = every legal move (default: 0)"
    )
    parser.add_argument(
        "--sliding", type=int, default=None,
        help="lazy_nmcs_v3 sliding mean window; 0 = cumulative mean (default: 0)"
    )
