import argparse
import logging
import os
import signal
import sys
import time

from dsmc.cli import add_search_args, search_overrides
from dsmc.config import SearchConfig
from dsmc.constants import (
    CHECKPOINT_DIR,
    CONSECUTIVE_FAILURE_WARNING_INTERVAL,
    MAX_CONSECUTIVE_FAILURES,
    NUM_BINS,
    SCORE_CACHE_DIR,
    TARGET_MOLECULE_COUNT,
)
from dsmc.methods.base import make_search
from dsmc.models import smiles_gen as SMILESgen
from dsmc.scoring.cache import ScoreCache
from dsmc.scoring.registry import ScorerContext, make_scorer
from dsmc.tools import result_writer
from dsmc.tools.checkpoint_utils import Checkpoint, request_checkpoint
from dsmc.tools.smiles_utils import get_valid_smiles

# todo add source/citation for these target distributions
# database from drug - from tristan rust
FDA_O_TO_C_RATIO = [
    0.117, 0.135, 0.156, 0.139, 0.113,
    0.115, 0.061, 0.037, 0.045, 0.009,
    0.016, 0.013, 0.005, 0.006, 0.002,
    0.003, 0.003, 0.001, 0.001, 0.013
]

FDA_N_TO_C_RATIO = [
    0.266, 0.180, 0.184, 0.128, 0.076,
    0.058, 0.031, 0.011, 0.016, 0.003,
    0.016, 0.011, 0.001, 0.003, 0.000,
    0.001, 0.002, 0.000, 0.000, 0.004
]

logger = logging.getLogger(__name__)

def parse_args():
    # example: dsmc --protein ar --level 3 --level1 vina --level2 aizynthfinder --level3 lipinski --checkpoint
    parser = argparse.ArgumentParser(description="DrugSynthMC molecule generation")
    add_search_args(parser)
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="Load/save checkpoint files; if not set, always start from scratch and save nothing"
    )
    return parser.parse_args()


def build_config(args) -> SearchConfig:
    return SearchConfig.from_sources(yaml_path=args.config, cli_overrides=search_overrides(args))


class RunState:
    """Molecule-count / bin-distribution progress for one job.

    Bundles the state a SLURM-killed run needs to resume so it can be
    passed around (and checkpointed) as one object instead of three
    parallel variables.
    """

    def __init__(self, job_name, OtoC_bins, NtoC_bins, enabled):
        self.molecule_count = 0
        self.OtoC_bins = OtoC_bins
        self.NtoC_bins = NtoC_bins
        self.enabled = enabled
        path = os.path.join(CHECKPOINT_DIR, f"{job_name}_checkpoint.json")
        self._checkpoint = Checkpoint(path, serializer="json")

    def load(self):
        data = self._checkpoint.load()
        if data is None:
            logger.info("No checkpoint found. Starting fresh.")
            return
        self.molecule_count = data["molecule_count"]
        self.OtoC_bins = data["OtoC_bins"]
        self.NtoC_bins = data["NtoC_bins"]
        logger.info(
            f"Checkpoint loaded: {self._checkpoint.path}\n"
            f"Previous molecules completed: {self.molecule_count}"
        )

    def save(self):
        self._checkpoint.save({
            "molecule_count": self.molecule_count,
            "OtoC_bins": self.OtoC_bins,
            "NtoC_bins": self.NtoC_bins
        })
        logger.info(
            f"Checkpoint saved: {self._checkpoint.path}\n"
            f"Molecules completed: {self.molecule_count}"
        )


def resolve_job_name(config, checkpoint_enabled):
    """Return (job_name, pointer). job_name embeds the start date, so a run
    resumed on a later calendar day would otherwise get a different name and
    miss its own checkpoints. With --checkpoint, the first start records its
    job name in a small pointer file and every restart reuses it; main()
    removes the pointer when the run completes. Without --checkpoint the
    name is always fresh (pointer is None)."""
    fresh = f"{config.protein}_{time.strftime('%Y%m%d')}/l{config.level}_r{config.run}_{config.algorithm}"
    if not checkpoint_enabled:
        return fresh, None
    pointer = Checkpoint(
        os.path.join(
            CHECKPOINT_DIR,
            f"{config.protein}_l{config.level}_r{config.run}_{config.algorithm}.job"
        ),
        serializer="json",
    )
    data = pointer.load()
    if data and data.get("job_name"):
        logger.info(f"Resuming job {data['job_name']} (from {pointer.path})")
        return data["job_name"], pointer
    pointer.save({"job_name": fresh})
    return fresh, pointer


def compute_ratios(bins, current_ratios):
    total = sum(bins)
    if total > 0:
        return [value / total for value in bins]
    return current_ratios


def find_target_ratio(fda_ratio, current_ratio):
    diff = 0.0
    target_ratio = 0.0
    for i in range(len(fda_ratio)):
        d = fda_ratio[i] - current_ratio[i]
        if d > diff:
            diff = d
            target_ratio = float(i) / len(fda_ratio)
    return target_ratio


def update_bins(bins, value):
    for i in range(len(bins)):
        if value < (i + 1) / len(bins):
            bins[i] += 1
            return
    # value >= 1.0 (e.g. more oxygens than carbons) belongs in the last,
    # open-ended bin instead of being silently dropped.
    bins[-1] += 1


def handle_usr1(signum, frame):
    """SLURM warns the job is about to be killed. Only sets a flag: the running
    search saves its own checkpoint at its next frame boundary, and RunState is
    already saved after every completed molecule (no file I/O or logging in a
    signal handler)."""
    request_checkpoint()


def run_molecule(
    config,
    mol_gen_state,
    job_name,
    o_to_c_target=None,
    n_to_c_target=None,
    cache=None,
):
    """Search for one molecule, then score the result. Returns None (molecule not
    counted) or (smiles, lipinski, docking, elapsed, carbon, nitrogen, oxygen)."""
    ctx = ScorerContext(
        protein=config.protein,
        search_depth=config.search_depth,
        o_to_c_target=o_to_c_target,
        n_to_c_target=n_to_c_target,
    )
    cache = cache if cache is not None else ScoreCache()
    molecule_start = time.time()
    state = make_search(config, ctx, job_name, cache).run(mol_gen_state.clone())
    if not state.terminal():
        logger.warning(
            "The search returned a non-terminal state.\n"
            "This molecule will not be counted."
        )
        return None
    logger.info("terminal!")
    final_smile = get_valid_smiles(state)
    if final_smile is None:
        logger.warning("terminal state is not RDKit-valid and will not be counted.")
        return None
    final_lip = make_scorer("lipinski", ctx).score(state)
    vina = make_scorer("vina", ctx)
    final_kd = cache.score(vina, state)
    if not isinstance(final_kd, (int, float)) or vina.is_failure(final_kd):
        logger.warning("final docking failed (no finite docking score); the molecule will not be counted.")
        return None
    elapsed_time = time.time() - molecule_start
    result_writer.writeline(
        f"{elapsed_time} {final_smile} {final_lip} {final_kd}\n",
        f"{job_name}"
    )
    carbon_count, nitrogen_count, oxygen_count = state.atom_counts()
    return final_smile, final_lip, final_kd, elapsed_time, carbon_count, nitrogen_count, oxygen_count


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [PID %(process)d] %(message)s",
        stream=sys.stdout,
    )
    program_start = time.perf_counter()
    logger.info("Starting DrugSynthMC checkpoint run")
    args = parse_args()
    config = build_config(args)
    checkpoint_enabled = args.checkpoint
    mol_gen_state = SMILESgen.State.new()
    OtoC_bins = [0.0] * NUM_BINS
    NtoC_bins = [0.0] * NUM_BINS
    OtoC_ratio = OtoC_bins.copy()
    NtoC_ratio = NtoC_bins.copy()
    job_name, job_pointer = resolve_job_name(config, checkpoint_enabled)
    logger.info(
        f"{config.describe()}\n"
        f"Job:        {job_name}\n"
        f"Checkpoint: {'on' if checkpoint_enabled else 'off (starting from scratch)'}"
    )
    run_state = RunState(job_name, OtoC_bins, NtoC_bins, checkpoint_enabled)
    if checkpoint_enabled:
        run_state.load()
    signal.signal(signal.SIGUSR1, handle_usr1)
    # shared by every molecule of this run (and, with --persistent-cache, by other processes / runs)
    cache = ScoreCache(SCORE_CACHE_DIR if config.persistent_cache else None)
    if run_state.molecule_count > 0:
        OtoC_ratio = compute_ratios(run_state.OtoC_bins, OtoC_ratio)
        NtoC_ratio = compute_ratios(run_state.NtoC_bins, NtoC_ratio)
    consecutive_failures = 0
    while run_state.molecule_count < TARGET_MOLECULE_COUNT:
        target_OtoC_ratio = find_target_ratio(FDA_O_TO_C_RATIO, OtoC_ratio)
        target_NtoC_ratio = find_target_ratio(FDA_N_TO_C_RATIO, NtoC_ratio)
        logger.info(
            "------------------------------------------\n"
            f"Starting molecule {run_state.molecule_count + 1}\n"
            f"Target O:C ratio: {target_OtoC_ratio}\n"
            f"Target N:C ratio: {target_NtoC_ratio}"
        )
        # Steer this molecule's Lipinskiness toward the FDA O:C / N:C
        # distributions (the LipinskiScorer's ratio terms).
        result = run_molecule(
            config,
            mol_gen_state,
            job_name,
            o_to_c_target=target_OtoC_ratio,
            n_to_c_target=target_NtoC_ratio,
            cache=cache,
        )
        if result is None:
            consecutive_failures += 1
            if consecutive_failures % CONSECUTIVE_FAILURE_WARNING_INTERVAL == 0:
                logger.warning(f"{consecutive_failures} consecutive molecule failures.")
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                logger.error(
                    f"Aborting after {consecutive_failures} consecutive molecule "
                    "failures: this looks like a systematic fault (docking / "
                    "synthesis / environment), not bad luck."
                )
                if run_state.enabled:
                    run_state.save()
                sys.exit(1)
            continue
        final_smile, final_lip, final_kd, elapsed_time, carbon_count, nitrogen_count, oxygen_count = result
        if carbon_count > 0:
            OtoC_value = oxygen_count / carbon_count
            NtoC_value = nitrogen_count / carbon_count
            update_bins(run_state.OtoC_bins, OtoC_value)
            update_bins(run_state.NtoC_bins, NtoC_value)
        else:
            logger.warning("molecule has zero carbon atoms.")
        run_state.molecule_count += 1
        consecutive_failures = 0
        OtoC_ratio = compute_ratios(run_state.OtoC_bins, OtoC_ratio)
        NtoC_ratio = compute_ratios(run_state.NtoC_bins, NtoC_ratio)
        if run_state.enabled:
            run_state.save()
        logger.info(
            f"Finished molecule {run_state.molecule_count}\n"
            f"SMILES: {final_smile}\n"
            f"Lipinskiness: {final_lip}\n"
            f"Docking score: {final_kd}\n"
            f"Elapsed time: {elapsed_time:.2f} s\n"
            f"Score cache: {cache.stats()}"
        )
    if job_pointer is not None:
        job_pointer.remove()  # run finished: the next start is a new job
    total_runtime = time.perf_counter() - program_start
    logger.info(
        "DrugSynthMC completed\n"
        f"Total molecules: {run_state.molecule_count}\n"
        f"Total runtime: {total_runtime:.2f} seconds"
    )

if __name__ == "__main__":
    main()
