import logging
import os
import subprocess
import time

from dsmc.constants import (
    DEFAULT_SEARCH_DEPTH,
    DOCKING_DIR,
    FAILED_DOCKING_SCORE,
    RECEPTOR_FILES,
    RESULT_DIR,
    SEARCH_DEPTH_ENV_VAR,
    VINA_GPU_BIN as VINA_GPU,
    VINA_GPU_THREADS,
    VINA_OPENCL_BINARY_PATH as OPENCL_BINARY_PATH,
    VINA_TIMEOUT,
)

logger = logging.getLogger(__name__)

# Per-process memoization of docking_score() by (protein, smiles, num_files).
# NMCS/lazy-NMCS/NRPA routinely re-evaluate the same candidate molecule
# across sibling playouts, and each miss costs ligand prep (scrub.py +
# obabel subprocesses) plus a full Vina/Vina-GPU run, so a repeat lookup is
# worth skipping entirely. Only successful affinities are cached;
# FAILED_DOCKING_SCORE is not, so a transient failure (GPU crash, timeout)
# can still succeed on a later retry instead of being poisoned forever.
_score_cache = {}

def prepare_ligand(protein, smile_string):
    logger.info("start preparing ligand")

    pdbqt_dir = f"{RESULT_DIR}/{protein}_pdbqt"
    os.makedirs(pdbqt_dir, exist_ok=True)

    pdbqt_path = f"{RESULT_DIR}/{protein}_pdbqt/{smile_string}.pdbqt"
    ligand_sdf_path = f"{RESULT_DIR}/{protein}_pdbqt/{smile_string}.sdf"

    # Generate SDF
    try:
        subprocess.run(
            [
                "scrub.py",
                smile_string,
                "-o", ligand_sdf_path,
                "--skip_tautomers",
                "--ph_low", "7",
                "--ph_high", "7",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    except subprocess.CalledProcessError as e:
        details = [f"SCRUB FAILED | SMILES: {smile_string}"]
        if e.stdout:
            details.append(f"STDOUT: {e.stdout}")
        if e.stderr:
            details.append(f"STDERR: {e.stderr}")
        logger.error(" | ".join(details))
        raise

    logger.info("sdf ready")

    # Convert SDF -> PDBQT
    try:
        subprocess.run(
            [
                "obabel",
                ligand_sdf_path,
                "-O", pdbqt_path,
                "-h",
                "--partialcharge", "eem",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    except subprocess.CalledProcessError as e:
        details = [f"OPENBABEL FAILED | SMILES: {smile_string}"]
        if e.stdout:
            details.append(f"STDOUT: {e.stdout}")
        if e.stderr:
            details.append(f"STDERR: {e.stderr}")
        logger.error(" | ".join(details))
        raise

    if not os.path.exists(pdbqt_path):
        raise FileNotFoundError(f"Ligand PDBQT was not created: {pdbqt_path}")

    if os.path.getsize(pdbqt_path) == 0:
        raise RuntimeError(f"Ligand PDBQT is empty: {pdbqt_path}")

    with open(pdbqt_path, "r") as f:
        ligand_content = f.read()

    if not ligand_content.strip():
        raise RuntimeError("Ligand PDBQT contains no data.")

    logger.info("ligand prepared")

    return pdbqt_path, ligand_content


def extract_affinity_table_from_stdout(stdout, stop_prefix="---"):

    lines = stdout.splitlines()
    table_started = False
    table_lines = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("-----+"):
            table_started = True
            table_lines.append(line)

        elif table_started:
            if stripped.startswith("-----+"):
                table_lines.append(line)
            elif stripped == "" or line.startswith("#"):
                continue
            elif line.startswith(stop_prefix):
                break
            else:
                if stripped != "":
                    table_lines.append(line)

    return "\n".join(table_lines)

def parse_affinity_values_from_table(table_text):

    affinities = []

    if not table_text:
        return affinities

    for line in table_text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            int(parts[0])  # first column must be the docking mode number
            affinity = float(parts[1])
        except (ValueError, IndexError):
            continue
        affinities.append(affinity)
    return affinities


def _run_docking_subprocess(command, engine_label, stop_prefix, protein, cluster_index, ligand_pdbqt_path):

    logger.info(f"Running {engine_label} command: {' '.join(command)}")
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=VINA_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        logger.error(
            f"{engine_label.upper()} TIMEOUT | protein={protein} "
            f"cluster={cluster_index} ligand={ligand_pdbqt_path}"
        )
        return None
    except Exception as e:
        logger.error(
            f"{engine_label.upper()} EXCEPTION | protein={protein} "
            f"cluster={cluster_index} ligand={ligand_pdbqt_path} | exception={e}"
        )
        return None
    if result.returncode != 0:
        message = (
            f"{engine_label.upper()} FAILED | protein={protein} "
            f"cluster={cluster_index} ligand={ligand_pdbqt_path} "
            f"| return_code={result.returncode} "
            f"| STDOUT: {result.stdout} | STDERR: {result.stderr}"
        )
        if result.returncode == -11:
            message += f" | {engine_label} crashed with SIGSEGV (segmentation fault)."

        logger.error(message)
        return None

    # Parse affinity from THIS docking run only
    affinities_table = extract_affinity_table_from_stdout(result.stdout, stop_prefix)
    if not affinities_table:
        logger.error(
            f"NO {engine_label.upper()} AFFINITY FOUND | protein={protein} "
            f"cluster={cluster_index} ligand={ligand_pdbqt_path}"
        )
        return None

    logger.info(affinities_table)
    current_affinities = parse_affinity_values_from_table(affinities_table)
    if not current_affinities:
        logger.error(
            f"COULD NOT PARSE {engine_label.upper()} AFFINITY | table={affinities_table}"
        )
        return None

    best_affinity = min(current_affinities)

    log = f"\n--- Affinity Table for {protein} Cluster {cluster_index} ---\n"
    log += affinities_table
    log += "\n\n"

    return best_affinity, log

def run_vina(args):
    protein, ligand_pdbqt_path, config_file, protein_file, cluster_index = args
    logger.info(f"Process {os.getpid()} starting CPU Vina docking for cluster {cluster_index}")

    command = [
        "vina",
        "--receptor", protein_file,
        "--ligand", ligand_pdbqt_path,
        "--config", config_file,
        "--num_modes", "1",
    ]

    outcome = _run_docking_subprocess(
        command, "CPU Vina", "---", protein, cluster_index, ligand_pdbqt_path
    )

    if outcome is None:
        return None, ""

    best_affinity, log = outcome

    logger.info(
        f"Process {os.getpid()} finished CPU docking for cluster {cluster_index} "
        f"| CPU Vina affinity for current ligand: {best_affinity}"
    )

    return best_affinity, log

def run_vinagpu(args):
    protein, ligand_pdbqt_path, config_file, protein_file, cluster_index = args

    logger.info(f"Process {os.getpid()} starting Vina-GPU docking for cluster {cluster_index}")

    # Set once per process by run_search.py/compare_methods.py from
    # SearchConfig.search_depth before any docking call; DEFAULT_SEARCH_DEPTH
    # here is only a fallback for callers that didn't go through those
    # entry points.
    search_depth = int(os.environ.get(SEARCH_DEPTH_ENV_VAR, DEFAULT_SEARCH_DEPTH))

    command = [
        VINA_GPU,
        "--receptor", protein_file,
        "--ligand", ligand_pdbqt_path,
        "--config", config_file,
        "--search_depth", str(search_depth),
        "--thread", str(VINA_GPU_THREADS),
        "--num_modes", "1",
        "--opencl_binary_path", OPENCL_BINARY_PATH,
    ]

    outcome = _run_docking_subprocess(
        command, "Vina-GPU", "Writing ligand", protein, cluster_index, ligand_pdbqt_path
    )

    if outcome is None:
        logger.warning("Falling back to CPU Vina...")
        return run_vina(args)

    best_affinity, log = outcome

    logger.info(
        f"Process {os.getpid()} finished Vina-GPU docking for cluster {cluster_index} "
        f"| Vina-GPU affinity for current ligand: {best_affinity}"
    )

    return best_affinity, log

def vina_multiprocessing(protein, ligand_pdbqt_path, config_file, num_files):

    start_time = time.time()

    log_path = f"{DOCKING_DIR}/{protein}.txt"

    with open(log_path, "w") as f:
        pass

    protein_file = os.path.join(
        f"{DOCKING_DIR}/{protein}/{protein}_structures",
        RECEPTOR_FILES.get(protein, f"{protein}.pdbqt"),
    )

    if not os.path.exists(protein_file):
        logger.error(f"RECEPTOR NOT FOUND | expected={protein_file}")
        return None

    args_list = [
        (protein, ligand_pdbqt_path, config_file, protein_file, i)
        for i in range(1, num_files + 1)
    ]

    # Vina-GPU docking. Runs in-process (no multiprocessing.Pool): every
    # caller today passes num_files=1, so the Pool used to spawn a worker
    # process just to run one synchronous subprocess call on it - pure
    # fork/IPC overhead with no parallelism gained. Vina-GPU itself already
    # parallelizes via its own --thread flag (VINA_GPU_THREADS).
    try:
        results = [run_vinagpu(args) for args in args_list]

    except Exception as e:
        logger.error(f"DOCKING FAILED | exception={e}")
        return None

    affinities = []
    logs = []

    for result in results:
        try:
            affinity, log_text = result
        except (TypeError, ValueError):
            logger.warning(f"Unexpected docking worker result: {result}")
            continue

        if affinity is not None:
            try:
                affinities.append(float(affinity))
            except (TypeError, ValueError):
                pass

        if log_text:
            logs.append(log_text)

    # Save current docking log for inspection only
    with open(log_path, "a") as log:
        for log_text in logs:
            log.write(log_text)

    time_taken = time.time() - start_time

    # Return affinity ONLY from current worker result(s)
    if affinities:
        best_affinity = min(affinities)
        logger.info(f"min affinity is {best_affinity}, multiprocessing time taken {time_taken}")
        return best_affinity

    logger.warning(
        f"No valid docking affinities were obtained | multiprocessing_time_taken={time_taken}"
    )
    return None

def docking_score(protein, smile_string, num_files):
    cache_key = (protein, smile_string, num_files)
    if cache_key in _score_cache:
        return _score_cache[cache_key]

    config_file = f"{DOCKING_DIR}/{protein}/{protein}_box.txt"

    ligand_pdbqt_path = None
    ligand_sdf_path = f"{RESULT_DIR}/{protein}_pdbqt/{smile_string}.sdf"

    try:
        # Prepare ligand
        ligand_pdbqt_path, ligand_pdbqt_content = prepare_ligand(protein, smile_string)

        logger.info("multiprocessing started")

        # todo: run_vinagpu() already falls back to run_vina() internally on
        # failure (see above) - check whether that's still the intended
        # policy, or whether GPU/CPU docking should be invoked separately.
        # Dock ligand
        best_affinity = vina_multiprocessing(
            protein, ligand_pdbqt_path, config_file, num_files
        )

        logger.info("multiprocessing finished")

        # Both GPU and CPU failed
        if best_affinity is None:
            logger.error(
                f"DOCKING FAILED | protein={protein} smiles={smile_string} "
                f"| GPU and CPU docking did not produce a valid affinity "
                f"| applying penalty affinity={FAILED_DOCKING_SCORE}"
            )
            return FAILED_DOCKING_SCORE

        _score_cache[cache_key] = best_affinity
        return best_affinity

    # Ligand preparation or unexpected failure
    except Exception as e:
        logger.error(
            f"DOCKING PIPELINE EXCEPTION | protein={protein} smiles={smile_string} "
            f"| exception={e} | applying penalty affinity={FAILED_DOCKING_SCORE}"
        )
        return FAILED_DOCKING_SCORE

    # Always clean temporary ligand files
    finally:
        if ligand_pdbqt_path is not None and os.path.exists(ligand_pdbqt_path):
            try:
                os.remove(ligand_pdbqt_path)
            except OSError as e:
                logger.warning(f"Could not remove PDBQT: {e}")

        if os.path.exists(ligand_sdf_path):
            try:
                os.remove(ligand_sdf_path)
            except OSError as e:
                logger.warning(f"Could not remove SDF: {e}")
