"""One place to find/change every fixed constant in DSMC, even ones only
used by a single module - so nothing needs hunting down across files.

Per-run tunables (protein, search depth, level, method, model, ...) still
belong in settings.config.SearchConfig instead, since those are meant to vary
per invocation (CLI flag / YAML / env var), not edited here.
"""

import os
from typing import Tuple

# RunState / run_search.py's outer molecule-generation loop. Also the
# default for DSMC_NMCS_CHECKPOINT_DIR (SearchCheckpointMixin's own,
# separate mid-search checkpoint) - both land in the same directory by
# default, just under different filenames, so they share one constant.
CHECKPOINT_DIR = "checkpoint"
NMCS_CHECKPOINT_DIR_ENV_VAR = "DSMC_NMCS_CHECKPOINT_DIR"
TARGET_MOLECULE_COUNT = 1000
NUM_BINS = 20

# Output/input directory names, relative to wherever a script is run from.
# RESULT_DIR: per-molecule result CSVs (utils.result_writer) and
# intermediate ligand files (scoring.vina). PROTEINS_DIR: per-protein
# receptor/config files scoring/vina.py reads (not written by DSMC itself).
# NGRAM_DB_PATH: n-gram statistics behind the move heuristic (game/smiles_gen.py).
RESULT_DIR = "result"
PROTEINS_DIR = "data/proteins"
NGRAM_DB_PATH = "data/ngrams/ngram_db_app_inv.json"
# Receptor PDBQT filename inside data/proteins/<protein>/<protein>_structures/.
# Proteins not listed here fall back to "<protein>.pdbqt".
RECEPTOR_FILES = {
    "ar": "ar_ap.pdbqt",
    "her2": "her2_kd.pdbqt",
}
CONSECUTIVE_FAILURE_WARNING_INTERVAL = 50
# run_search.py aborts (non-zero exit) after this many molecules in a row
# that fail to produce a valid, scored result - almost always a systematic
# fault (broken docking/GPU/synthesis setup), not bad luck.
MAX_CONSECUTIVE_FAILURES = 50

# Valid values of SearchConfig.algorithm / --algorithm.
SEARCH_ALGORITHMS = ("nmcs", "nrpa")
# Valid values of --tie-break / --result (NMCS only).
TIE_BREAKS = ("none", "lipinski")
RESULT_MODES = ("best-terminal", "frame-best")
# --level1 .. --level<MAX_LEVEL_FLAGS> exist on the command line (a YAML file
# may name any level up to --level).
MAX_LEVEL_FLAGS = 8

# compare_methods.py: give up on a preset after this many failed molecules in a row.
MAX_COMPARISON_CONSECUTIVE_FAILURES = 50

# NRPA search depth/budget (search.nrpa).
NRPA_ITERATIONS_PER_LEVEL = 100
NRPA_MAX_MOLECULE_CALLS = 80000
NRPA_POLICY_LENGTH = 16  # one weight per MoveType code

# Checkpoint payload format (search.checkpoint.SearchCheckpointMixin).
CHECKPOINT_VERSION = 2  # bump if a checkpoint payload's shape changes incompatibly
CHECKPOINT_INTERVAL = int(os.environ.get("DSMC_CHECKPOINT_INTERVAL", "900"))

# Default Vina-GPU search depth (SearchConfig.search_depth / --search-depth).
DEFAULT_SEARCH_DEPTH = 16

# Same reasoning for the run number (settings.config.SearchConfig.run), read
# directly by cli.py's --run help text too.
RUN_ENV_VAR = "DSMC_RUN"
DEFAULT_RUN = 1

# Default of --workers: the size of the shared worker pool (search.pool)
# that evaluates level-1 candidates (random playout + score) in parallel, where
# almost all docking / synthesis calls happen, and runs the opt-in variants
# (--pool-estimates, --parallel-level, --nrpa-batch). 1 = no pool.
DEFAULT_WORKERS = os.cpu_count() or 1

# Directory of the persistent score cache (--persistent-cache): JSONL shards, one
# per process, so any shared filesystem works (scoring.cache).
SCORE_CACHE_DIR = os.environ.get("DSMC_SCORE_CACHE_DIR", "score_cache")

# Vina / Vina-GPU docking (scoring.vina).
VINA_GPU_BIN = os.environ.get(
    "DSMC_VINA_GPU_BIN",
    "/scratch/prj/rcmb_drugsynthmc/DrugSynthMC2/"
    "Vina-GPU-2.1/AutoDock-Vina-GPU-2.1/"
    "AutoDock-Vina-GPU-2-1"
)
VINA_OPENCL_BINARY_PATH = os.environ.get(
    "DSMC_VINA_OPENCL_PATH",
    "/scratch/prj/rcmb_drugsynthmc/DrugSynthMC2/"
    "Vina-GPU-2.1/AutoDock-Vina-GPU-2.1"
)
VINA_GPU_THREADS = int(os.environ.get("DSMC_VINA_THREADS", "8000"))
VINA_TIMEOUT = 600

# Sentinel/failure scores shared across docking, synthesis, and the State
# models (lower = better for both, so a "failed" score must be high).
FAILED_DOCKING_SCORE = 1000.0
FAILED_SYNTHESIS_SCORE = 1000.0
UNSOLVED_SYNTHESIS_SCORE = 1.0

# Move-generation algorithm defaults (game.smiles_gen.State).
# NGRAM_LEN/PRUNING_MOVE_TR/MIN_RING_LEN/MAX_RING_LEN are
# class-attribute defaults State can still override; today it doesn't, so
# these are the effective values.
ATOMS = ['C', 'O', 'N', 'F', 'S', 'P', 'U', 'M', 'L', 'W']
NUMBERS = ['1', '2', '3', '4', '5', '6', '7', '8', '9']
NGRAM_LEN = 3
PRUNING_MOVE_TR = 0.001  # frequency under which a move is pruned, deemed too rare
MIN_RING_LEN = 5
MAX_RING_LEN = 7
# Log-score State.heuristic() returns when an n-gram context WAS seen in
# training but the specific move being scored never followed it there -
# i.e. the data says this move is effectively forbidden, not "unknown".
# Must be low enough that math.exp(NGRAM_UNOBSERVED_MOVE_LOG_SCORE) stays
# under PRUNING_MOVE_TR (0.001, i.e. below math.log(0.001) =~ -6.9) with
# margin to spare, while staying finite so heuristic_weight * score can't
# produce +/-inf in softmax_choice().
NGRAM_UNOBSERVED_MOVE_LOG_SCORE = -50.0

# Per-atom covalence used by play() when adding an atom.
ATOM_COVALENCE = {
    'C': 3, 'N': 2, 'O': 1, 'F': 0, 'S': 1, 'U': 1, 'M': 1, 'L': 0, 'W': 0,
}

# AiZynthFinder synthesis-feasibility check (scoring.aizynth).
# Default config path matches configs/aizynth_config.yml, whose
# expansion/filter/stock entries point at ../aizynth_data/ - AiZynthFinder
# resolves those paths relative to the config file's own directory, not
# the process's working directory, so they must stay in sync with
# wherever this file points.
AIZYNTH_CONFIG_PATH = os.environ.get("DSMC_AIZYNTH_CONFIG", "configs/aizynth_config.yml")
AIZYNTH_STOCK_NAME = os.environ.get("DSMC_AIZYNTH_STOCK", "zinc")
AIZYNTH_POLICY_NAME = os.environ.get("DSMC_AIZYNTH_POLICY", "uspto")
AIZYNTH_ITERATION_LIMIT = int(os.environ.get("DSMC_AIZYNTH_ITERATION_LIMIT", "25"))
AIZYNTH_MAX_TRANSFORMS = int(os.environ.get("DSMC_AIZYNTH_MAX_TRANSFORMS", "3"))
AIZYNTH_TIME_LIMIT = float(os.environ.get("DSMC_AIZYNTH_TIME_LIMIT", "10"))

# ASKCOS v2 retrosynthesis server (scoring.askcos): a self-hosted deployment
# reached over HTTP. Defaults follow the example script examples/mcts_query.py of
# askcos2_core (template_relevance / "reaxys" templates, depth 6, 500 iterations),
# except the time budget per molecule, which is the main cost knob.
ASKCOS_URL = os.environ.get("DSMC_ASKCOS_URL", "http://localhost:9100")
ASKCOS_EXPANSION_TIME = float(os.environ.get("DSMC_ASKCOS_EXPANSION_TIME", "5"))   # seconds of tree search
ASKCOS_MAX_DEPTH = int(os.environ.get("DSMC_ASKCOS_MAX_DEPTH", "6"))
ASKCOS_MAX_ITERATIONS = int(os.environ.get("DSMC_ASKCOS_MAX_ITERATIONS", "500"))
ASKCOS_RETRO_MODEL = os.environ.get("DSMC_ASKCOS_RETRO_MODEL", "reaxys")           # template set of the server
ASKCOS_HTTP_MARGIN = 30.0   # seconds added to the expansion time for the HTTP timeout

LEGAL_BONDS: frozenset[Tuple[str, str, int]] = frozenset({
    ('C', 'C', 1),
    ('C', 'O', 1),
    ('C', 'N', 1),
    ('C', 'F', 1),
    ('C', 'S', 1),
    ('C', 'P', 1),
    ('C', 'B', 1),
    ('O', 'B', 1),
    ('C', 'c', 1),
    ('C', 'I', 1),
    ('O', 'N', 1),
    ('N', 'N', 1),
    ('N', 'S', 1),
    ('N', 'P', 1),
    ('P', 'S', 1),
    ('C', 'C', 2),
    ('C', 'O', 2),
    ('C', 'N', 2),
    ('C', 'S', 2),
    ('O', 'N', 2),
    ('O', 'S', 2),
    ('N', 'N', 2),
    ('N', 'P', 2),
    ('S', 'P', 2),
    ('C', 'N', 3),
    ('C', 'C', 3)
})
