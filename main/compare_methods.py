import argparse
import logging
import os
import sys
import time

from settings.config import PROCESS_WIDE_KEYS, Config, find_config, read_yaml
from search.base import make_search, setup_process
from game import smiles_gen as SMILESgen
from scoring.base import FAILED_DOCKING_SCORE, UNSOLVED_SYNTHESIS_SCORE
from scoring.cache import ScoreCache
from scoring.registry import ScorerContext, make_scorer
from utils.result_writer import writeline
from utils.smiles_utils import get_valid_smiles

logger = logging.getLogger(__name__)

DEFAULT_PRESETS = ["configs/nmcs.yml", "configs/lazy_nmcs.yml", "configs/nrpa.yml"]
DEFAULT_COUNT = 20     # molecules per preset when the comparison file has no `count`


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare search configurations: every preset generates `count` molecules, "
                    "each judged by Vina and AiZynthFinder. Everything is set in the comparison "
                    "config file (see configs/compare.yml)."
    )
    parser.add_argument(
        "--config", default=None, metavar="FILE",
        help="Comparison config (a path, or a file name of configs/): `presets` lists the preset "
             "files, every other key is shared by all presets (count, protein, paths, ...). "
             f"Without it: the presets {' '.join(DEFAULT_PRESETS)}, count {DEFAULT_COUNT}."
    )
    return parser.parse_args()


def build_configs(args):
    """[(preset name, Config)] of a comparison config file.

    The file's keys other than `presets` are the settings shared by every preset; each
    preset file (the search settings, like configs/nmcs.yml) is laid over them. A preset
    may not set the process-wide keys (paths, game, vina, aizynthfinder, askcos,
    ngrams_file): the n-gram table, the folders and the binaries are the same for all."""
    shared = dict(read_yaml(find_config(args.config))) if args.config else {"count": DEFAULT_COUNT}
    presets = shared.pop("presets", DEFAULT_PRESETS)
    if not isinstance(presets, list) or not presets:
        raise ValueError("`presets` must be a non-empty list of config files")
    configs = []
    for path in presets:
        found = find_config(path)
        own = read_yaml(found)
        clash = sorted(set(own) & set(PROCESS_WIDE_KEYS))
        if clash:
            raise ValueError(f"preset {found} sets {clash}, which are shared by all presets: "
                             "put them in the comparison config file")
        configs.append((os.path.splitext(os.path.basename(found))[0],
                        Config.from_dict({**shared, **own}, where=found)))
    return configs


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


def run_preset(name, config, job_name, comparison_csv, cache):
    count = config.count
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
            if consecutive_failures >= config.max_consecutive_failures:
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
            if consecutive_failures >= config.max_consecutive_failures:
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
    setup_process(presets[0][1])   # the process-wide settings are the same for every preset
    date_str = time.strftime("%Y%m%d")
    first = presets[0][1]
    job_name = f"{first.protein}_{date_str}/l{first.level}_r{first.run}_compare"
    comparison_csv = f"{job_name}_comparison"
    writeline(COMPARISON_CSV_HEADER, comparison_csv)
    # one cache for every preset: persistent as soon as one preset asks for it
    cache = ScoreCache(first.paths.score_cache_dir if any(c.persistent_cache for _, c in presets) else None)
    results = []
    for name, config in presets:
        logger.info(f"Preset {name}:\n{config.describe()}")
        results.append(run_preset(name, config, job_name, comparison_csv, cache))
    print_summary(results)
    logger.info(f"Per-molecule results written to {first.paths.result_dir}/{comparison_csv}.csv")


if __name__ == "__main__":
    main()
