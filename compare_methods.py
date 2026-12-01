import argparse
import copy
import logging
import os
import sys
import time

from dsmc.cli import add_search_args, parse_known_with_warning
from dsmc.config import SearchConfig
from dsmc.constants import (
    FAILED_DOCKING_SCORE,
    MAX_COMPARISON_CONSECUTIVE_FAILURES,
    SEARCH_DEPTH_ENV_VAR,
    UNSOLVED_SYNTHESIS_SCORE,
)
from dsmc.methods import revNMCS_retrosyn
from dsmc.methods import lazy_nmcs_v3
from dsmc.methods import nrpa
from dsmc.models import smiles_gen as SMILESgen
from dsmc.tools.result_writer import writeline
from dsmc.tools.smiles_utils import get_valid_smiles

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare revNMCS vs lazy_nmcs_v3 molecule generation"
    )
    add_search_args(parser)
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Completed molecules to generate per method (default: 20)"
    )
    parser.add_argument(
        "--heuristic-w", type=float, default=None, dest="heuristic_w",
        help="Weight applied to the move heuristic during playout (default: 1.0)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-molecule search timeout in seconds (0 = no timeout)"
    )
    return parse_known_with_warning(parser, logger)


def build_config(args) -> SearchConfig:
    return SearchConfig.from_sources(
        yaml_path=args.config,
        cli_overrides={
            "protein": args.protein,
            "level": args.level,
            "run": args.run,
            "search_depth": args.search_depth,
            "r": args.r,
            "p": args.p,
            "p_budget": args.p_budget,
            "sliding": args.sliding,
            "heuristic_w": args.heuristic_w,
            "timeout": args.timeout,
        },
    )


def evaluate_molecule(state, protein):
    """Judged the same way regardless of DSMC_SCORING_BACKEND, for a fair comparison."""
    synth = state.synth_score()
    kd = state.kd_score(protein)
    synthesizable = synth < UNSOLVED_SYNTHESIS_SCORE
    dockable = kd < FAILED_DOCKING_SCORE
    return synthesizable, dockable, synth, kd


COMPARISON_CSV_HEADER = (
    "method,molecule_num,smiles,synth_score,kd_score,"
    "synthesizable,dockable,elapsed_s\n"
)


def run_method(name, generate_fn, template_state, config, count, job_name, comparison_csv):

    synthesizable_count = 0
    dockable_count = 0
    both_count = 0
    completed = 0
    attempts = 0
    consecutive_failures = 0
    gave_up = False
    molecule_job_name = f"{job_name}_{name}"
    while completed < count:
        attempts += 1
        state = copy.deepcopy(template_state)
        start = time.perf_counter()
        final_state = generate_fn(state, molecule_job_name)
        elapsed = time.perf_counter() - start
        if not final_state.terminal():
            consecutive_failures += 1
            logger.warning(f"[{name}] attempt {attempts}: non-terminal result, skipped")
            if consecutive_failures >= MAX_COMPARISON_CONSECUTIVE_FAILURES:
                logger.warning(
                    f"[{name}] giving up after {consecutive_failures} "
                    "consecutive non-terminal/invalid attempts"
                )
                gave_up = True
                break
            continue
        final_smile = get_valid_smiles(final_state)
        if final_smile is None:
            consecutive_failures += 1
            logger.warning(f"[{name}] attempt {attempts}: RDKit-invalid result, skipped")
            if consecutive_failures >= MAX_COMPARISON_CONSECUTIVE_FAILURES:
                logger.warning(
                    f"[{name}] giving up after {consecutive_failures} "
                    "consecutive non-terminal/invalid attempts"
                )
                gave_up = True
                break
            continue
        consecutive_failures = 0
        synthesizable, dockable, synth, kd = evaluate_molecule(final_state, config.protein)
        completed += 1
        if synthesizable:
            synthesizable_count += 1
        if dockable:
            dockable_count += 1
        if synthesizable and dockable:
            both_count += 1
        logger.info(
            f"[{name}] molecule {completed}/{count} (attempt {attempts}): "
            f"{final_smile} synth={synth:.3f} kd={kd:.3f} "
            f"synthesizable={synthesizable} dockable={dockable} "
            f"({elapsed:.1f}s)"
        )
        writeline(
            f"{name},{completed},{final_smile},{synth},{kd},"
            f"{synthesizable},{dockable},{elapsed:.3f}\n",
            comparison_csv
        )
    return {
        "name": name,
        "attempts": attempts,
        "completed": completed,
        "synthesizable": synthesizable_count,
        "dockable": dockable_count,
        "both": both_count,
        "gave_up": gave_up,
    }


def print_summary(results):

    logger.info("=== Comparison summary ===")
    for r in results:
        gave_up_note = " [gave up early]" if r["gave_up"] else ""
        logger.info(
            f"{r['name']}: {r['completed']} completed in {r['attempts']} attempts, "
            f"{r['synthesizable']}/{r['completed']} synthesizable, "
            f"{r['dockable']}/{r['completed']} dockable, "
            f"{r['both']}/{r['completed']} both{gave_up_note}"
        )


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [PID %(process)d] %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()
    config = build_config(args)
    # Must happen before any docking call; docking.py reads this at call time.
    os.environ[SEARCH_DEPTH_ENV_VAR] = str(config.search_depth)
    date_str = time.strftime("%Y%m%d")
    job_name = f"{config.protein}_{date_str}/l{config.level}_r{config.run}_compare"
    comparison_csv = f"{job_name}_comparison"
    writeline(COMPARISON_CSV_HEADER, comparison_csv)
    template_state = SMILESgen.State.new()
    def gen_revnmcs(state, job):
        return revNMCS_retrosyn.launch_nmcs(
            config.protein,
            state,
            config.level,
            config.heuristic_w,
            False,
            config.timeout,
            job
        )
    def gen_lazy(state, job):
        return lazy_nmcs_v3.launch_lazy_nmcs_v3(
            state,
            config.level,
            config.r,
            config.p,
            config.p_budget,
            config.heuristic_w,
            config.timeout,
            config.sliding,
            False,
            job
        )
    def gen_nrpa(state, job):
        # nrpa.launch_nrpa ignores the passed-in state and always starts
        # from State.new() internally, so `state` is unused here.
        return nrpa.launch_nrpa(config.protein, config.level, config.timeout, job)
    results = [
        run_method("revnmcs", gen_revnmcs, template_state, config, args.count, job_name, comparison_csv),
        run_method("lazy_nmcs_v3", gen_lazy, template_state, config, args.count, job_name, comparison_csv),
        run_method("nrpa", gen_nrpa, template_state, config, args.count, job_name, comparison_csv),
    ]
    print_summary(results)
    logger.info(f"Per-molecule results written to result/{comparison_csv}.csv")


if __name__ == "__main__":
    main()
