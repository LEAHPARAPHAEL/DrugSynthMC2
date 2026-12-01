import argparse
import signal
import time
import os
import copy
import math
import logging
import sys

from dsmc.cli import add_search_args, parse_known_with_warning
from dsmc.config import SearchConfig
from dsmc.constants import (
    CHECKPOINT_DIR,
    CONSECUTIVE_FAILURE_WARNING_INTERVAL,
    NUM_BINS,
    SEARCH_DEPTH_ENV_VAR,
    TARGET_MOLECULE_COUNT,
)
from dsmc.models import smiles_gen as SMILESgen
from dsmc.tools import result_writer
from dsmc.tools.checkpoint_utils import Checkpoint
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
    # example: dsmc --protein up1r59 --level 4 --run 2 --checkpoint
    parser = argparse.ArgumentParser(description="DrugSynthMC checkpoint run")
    add_search_args(parser)
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="Load/save checkpoint files; if not set, always start from scratch and save nothing"
    )
    return parse_known_with_warning(parser, logger)


def build_config(args) -> SearchConfig:
    return SearchConfig.from_sources(
        yaml_path=args.config,
        cli_overrides={
            "protein": args.protein,
            "level": args.level,
            "run": args.run,
            "method": args.method,
            "search_depth": args.search_depth,
            "r": args.r,
            "p": args.p,
            "p_budget": args.p_budget,
            "sliding": args.sliding,
        },
    )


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


def count_atoms(smiles):
    carbon_count = 0.0
    nitrogen_count = 0.0
    oxygen_count = 0.0
    for atom in smiles:
        if atom == "N":
            nitrogen_count += 1
        if atom == "C":
            carbon_count += 1
        if atom == "U":
            oxygen_count += 2
        if atom == "O":
            oxygen_count += 1
        if atom == "M":
            oxygen_count += 1
    return carbon_count, nitrogen_count, oxygen_count


def update_bins(bins, value):
    for i in range(len(bins)):
        if value < (i + 1) / len(bins):
            bins[i] += 1
            break


def handle_usr1(run_state, method_module, signum, frame):

    logger.info(
        "USR1 received from Slurm\n"
        "Saving checkpoint..."
    )
    method_module.request_checkpoint()
    if run_state.enabled:
        run_state.save()
    else:
        logger.info("Checkpointing disabled - nothing to save.")
    logger.info("Checkpoint completed")


def run_molecule(
    config,
    method_module,
    mol_gen_state,
    job_name,
    verbose,
):
    target_state = copy.deepcopy(mol_gen_state)
    molecule_start = time.time()
    if config.method == "revnmcs":
        state = method_module.launch_nmcs(
            config.protein,
            target_state,
            level=config.level,
            heuristic_w=config.heuristic_w,
            verbose=verbose,
            timeout=config.timeout,
            register_name=job_name
        )
    elif config.method == "lazy_nmcs_v3":
        state = method_module.launch_lazy_nmcs_v3(
            target_state,
            config.level,
            config.r,
            config.p,
            config.p_budget,
            config.heuristic_w,
            config.timeout,
            config.sliding,
            verbose,
            job_name
        )
    else:
        state = method_module.launch_nrpa(
            config.protein,
            config.level,
            config.timeout,
            job_name
        )
    if not state.terminal():
        logger.warning(
            "NMCS returned a non-terminal state.\n"
            "This molecule will not be counted."
        )
        return None
    logger.info("terminal!")
    final_smile = get_valid_smiles(state)
    if final_smile is None:
        logger.warning("terminal state is not RDKit-valid and will not be counted.")
        return None
    final_lip = state.lipinskiness()
    # Ring-composition scoring was a chembl_ring-only feature; kept as
    # output columns for format compatibility, always 0.0 now.
    final_ringcomp = 0.0
    final_ringcomp_weighted = 0.0
    final_kd = state.kd_score(config.protein)
    if not isinstance(final_kd, (int, float)) or not math.isfinite(final_kd):
        logger.warning("terminal molecule has no finite docking score and will not be counted.")
        return None
    elapsed_time = time.time() - molecule_start
    result_writer.writeline(
        f"{elapsed_time} "
        f"{final_smile} "
        f"{final_lip} "
        f"{final_kd} "
        f"{final_ringcomp} "
        f"{final_ringcomp_weighted}\n",
        f"{job_name}"
    )
    carbon_count, nitrogen_count, oxygen_count = count_atoms(state.SMILE)
    return (
        final_smile, final_lip, final_kd, final_ringcomp, final_ringcomp_weighted,
        elapsed_time, carbon_count, nitrogen_count, oxygen_count
    )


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
    # Must happen before any docking call; docking.py reads this at call time.
    os.environ[SEARCH_DEPTH_ENV_VAR] = str(config.search_depth)
    if config.method == "revnmcs":
        from dsmc.methods import revNMCS_retrosyn as method_module
    elif config.method == "lazy_nmcs_v3":
        from dsmc.methods import lazy_nmcs_v3 as method_module
    else:
        from dsmc.methods import nrpa as method_module
    mol_gen_state = SMILESgen.State.new()
    v = True
    OtoC_bins = [0.0] * NUM_BINS
    NtoC_bins = [0.0] * NUM_BINS
    OtoC_ratio = OtoC_bins.copy()
    NtoC_ratio = NtoC_bins.copy()
    date_str = time.strftime("%Y%m%d")
    job_name = f"{config.protein}_{date_str}/l{config.level}_r{config.run}"
    logger.info(
        f"Protein:    {config.protein}\n"
        f"Level:      {config.level}\n"
        f"Run:        {config.run}\n"
        f"Method:     {config.method}\n"
        f"Job:        {job_name}\n"
        f"Checkpoint: {'on' if checkpoint_enabled else 'off (starting from scratch)'}"
    )
    run_state = RunState(job_name, OtoC_bins, NtoC_bins, checkpoint_enabled)
    if checkpoint_enabled:
        run_state.load()
    # handle_usr1 takes run_state/method_module explicitly rather than
    # closing over them, so the dependency is visible at the registration
    # call below.
    signal.signal(
        signal.SIGUSR1,
        lambda signum, frame: handle_usr1(run_state, method_module, signum, frame)
    )
    if run_state.molecule_count > 0:
        OtoC_ratio = compute_ratios(run_state.OtoC_bins, OtoC_ratio)
        NtoC_ratio = compute_ratios(run_state.NtoC_bins, NtoC_ratio)
    # todo: no cap/abort on repeated failures yet - decide on a policy
    # once we know what "stuck" looks like for this job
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
        result = run_molecule(
            config,
            method_module,
            mol_gen_state,
            job_name,
            v,
        )
        if result is None:
            consecutive_failures += 1
            if consecutive_failures % CONSECUTIVE_FAILURE_WARNING_INTERVAL == 0:
                logger.warning(f"{consecutive_failures} consecutive molecule failures.")
            continue
        (
            final_smile, final_lip, final_kd, final_ringcomp, final_ringcomp_weighted,
            elapsed_time, carbon_count, nitrogen_count, oxygen_count
        ) = result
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
            f"Ring composition score: {final_ringcomp}\n"
            f"Weighted ring composition: {final_ringcomp_weighted}\n"
            f"Elapsed time: {elapsed_time:.2f} s"
        )
        v = False
    total_runtime = time.perf_counter() - program_start
    logger.info(
        "DrugSynthMC completed\n"
        f"Total molecules: {run_state.molecule_count}\n"
        f"Total runtime: {total_runtime:.2f} seconds"
    )

if __name__ == "__main__":
    main()
