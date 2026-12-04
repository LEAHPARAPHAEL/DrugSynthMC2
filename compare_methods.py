import argparse
import logging
import os
import sys
import time

from dsmc.cli import add_search_args, search_overrides
from dsmc.config import SearchConfig
from dsmc.constants import (
    FAILED_DOCKING_SCORE,
    MAX_COMPARISON_CONSECUTIVE_FAILURES,
    SCORE_CACHE_DIR,
    UNSOLVED_SYNTHESIS_SCORE,
)
from dsmc.methods.base import make_search
from dsmc.models import smiles_gen as SMILESgen
from dsmc.scoring.cache import ScoreCache
from dsmc.scoring.registry import ScorerContext, make_scorer
from dsmc.tools.result_writer import writeline
from dsmc.tools.smiles_utils import get_valid_smiles

logger = logging.getLogger(__name__)

DEFAULT_PRESETS = ("configs/nmcs.yml", "configs/lazy_nmcs.yml", "configs/nrpa.yml")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare search configurations: every preset (a YAML file holding a full "
                    "SearchConfig) generates --count molecules, each judged by Vina and AiZynthFinder. "
                    "Search flags given here override the same key in every preset."
    )
    parser.add_argument(
        "--presets", nargs="+", default=list(DEFAULT_PRESETS), metavar="YAML",
        help=f"Preset files to compare (default: {' '.join(DEFAULT_PRESETS)})"
    )
    add_search_args(parser, with_config=False)
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Completed molecules to generate per preset (default: 20)"
    )
    return parser.parse_args()


def build_configs(args):
    """[(preset name, SearchConfig)] for every --presets file."""
    overrides = search_overrides(args)
    return [
        (os.path.splitext(os.path.basename(path))[0],
         SearchConfig.from_sources(yaml_path=path, cli_overrides=overrides))
        for path in args.presets
    ]


def evaluate_molecule(state, vina, aizynthfinder, cache=None):
    """Judged by both Vina and AiZynthFinder whatever the preset optimised, for a fair comparison."""
    cache = cache if cache is not None else ScoreCache()
    synth = cache.score(aizynthfinder, state)
    kd = cache.score(vina, state)
    synthesizable = synth < UNSOLVED_SYNTHESIS_SCORE
    dockable = kd < FAILED_DOCKING_SCORE
    return synthesizable, dockable, synth, kd


COMPARISON_CSV_HEADER = (
    "preset,molecule_num,smiles,synth_score,kd_score,"
    "synthesizable,dockable,elapsed_s\n"
)


def run_preset(name, config, count, job_name, comparison_csv, cache):
    ctx = ScorerContext(protein=config.protein, search_depth=config.search_depth)
    vina, aizynthfinder = make_scorer("vina", ctx), make_scorer("aizynthfinder", ctx)
    template_state = SMILESgen.State.new()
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
        state = template_state.clone()
        start = time.perf_counter()
        final_state = make_search(config, ctx, molecule_job_name, cache).run(state)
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
        synthesizable, dockable, synth, kd = evaluate_molecule(final_state, vina, aizynthfinder, cache)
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
    presets = build_configs(args)
    date_str = time.strftime("%Y%m%d")
    first = presets[0][1]
    job_name = f"{first.protein}_{date_str}/l{first.level}_r{first.run}_compare"
    comparison_csv = f"{job_name}_comparison"
    writeline(COMPARISON_CSV_HEADER, comparison_csv)
    # one cache for every preset: persistent as soon as one preset asks for it
    cache = ScoreCache(SCORE_CACHE_DIR if any(c.persistent_cache for _, c in presets) else None)
    results = []
    for name, config in presets:
        logger.info(f"Preset {name}:\n{config.describe()}")
        results.append(run_preset(name, config, args.count, job_name, comparison_csv, cache))
    print_summary(results)
    logger.info(f"Per-molecule results written to result/{comparison_csv}.csv")


if __name__ == "__main__":
    main()
