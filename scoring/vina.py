"""AutoDock Vina / Vina-GPU docking affinity (kcal/mol, lower = better).

Self-contained, like the other scorers: the whole docking pipeline (ligand preparation
with scrub.py + obabel, Vina-GPU with CPU Vina fallback, output parsing) lives in this
file. The per-protein inputs (box + receptor files) are plain data under
`paths.proteins_dir` of the config (`data/proteins/<protein>/`). Paths, binaries and
timeouts come from the `paths` and `vina` sections of the active config (settings.config).
"""

import hashlib
import logging
import os
import subprocess
import time
import uuid

from scoring.base import FAILED_DOCKING_SCORE, WORKER, Scorer
from settings.config import active

logger = logging.getLogger(__name__)


def receptor_path(protein, config=None):
    """The receptor PDBQT of `protein` (see `vina.receptor_files` in the config; the active configuration by default)."""
    config = config or active()
    receptor = config.vina.receptor_files.get(protein, f"{protein}.pdbqt")
    return os.path.join(f"{config.paths.proteins_dir}/{protein}/{protein}_structures", receptor)


def ligand_paths(protein, smile_string):
    """(pdbqt path, sdf path) of the temporary ligand files of ONE docking call.

    The names are unique per call (SMILES digest + pid + random suffix), so
    concurrent docking of the same molecule, in one process or several, never
    shares files; they also stay short for very long SMILES."""
    directory = f"{active().paths.result_dir}/{protein}_pdbqt"
    digest = hashlib.sha1(smile_string.encode()).hexdigest()[:12]
    stem = f"{directory}/lig_{digest}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    return f"{stem}.pdbqt", f"{stem}.sdf"


def prepare_ligand(protein, smile_string, pdbqt_path, ligand_sdf_path):
    """SMILES -> SDF (scrub.py) -> PDBQT (obabel) at the given paths."""
    logger.info("start preparing ligand")

    os.makedirs(f"{active().paths.result_dir}/{protein}_pdbqt", exist_ok=True)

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


def _run_docking_subprocess(command, engine_label, stop_prefix, protein, ligand_pdbqt_path):

    logger.info(f"Running {engine_label} command: {' '.join(command)}")
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=active().vina.timeout,
        )
    except subprocess.TimeoutExpired:
        logger.error(
            f"{engine_label.upper()} TIMEOUT | protein={protein} "
            f"ligand={ligand_pdbqt_path}"
        )
        return None
    except Exception as e:
        logger.error(
            f"{engine_label.upper()} EXCEPTION | protein={protein} "
            f"ligand={ligand_pdbqt_path} | exception={e}"
        )
        return None
    if result.returncode != 0:
        message = (
            f"{engine_label.upper()} FAILED | protein={protein} "
            f"ligand={ligand_pdbqt_path} "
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
            f"ligand={ligand_pdbqt_path}"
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

    log = f"\n--- Affinity Table for {protein} ---\n"
    log += affinities_table
    log += "\n\n"

    return best_affinity, log

def run_vina(protein, ligand_pdbqt_path, config_file, protein_file):
    """CPU Vina. Returns (best affinity or None, log text)."""
    logger.info(f"Process {os.getpid()} starting CPU Vina docking")

    command = [
        "vina",
        "--receptor", protein_file,
        "--ligand", ligand_pdbqt_path,
        "--config", config_file,
        "--num_modes", "1",
    ]

    outcome = _run_docking_subprocess(
        command, "CPU Vina", "---", protein, ligand_pdbqt_path
    )

    if outcome is None:
        return None, ""

    best_affinity, log = outcome

    logger.info(
        f"Process {os.getpid()} finished CPU docking "
        f"| CPU Vina affinity for current ligand: {best_affinity}"
    )

    return best_affinity, log

def run_vinagpu(protein, ligand_pdbqt_path, config_file, protein_file, search_depth):
    """Vina-GPU, falling back to CPU Vina when it fails.
    Returns (best affinity or None, log text)."""

    logger.info(f"Process {os.getpid()} starting Vina-GPU docking")

    vina = active().vina
    command = [
        vina.gpu_bin,
        "--receptor", protein_file,
        "--ligand", ligand_pdbqt_path,
        "--config", config_file,
        "--search_depth", str(search_depth),
        "--thread", str(vina.gpu_threads),
        "--num_modes", "1",
        "--opencl_binary_path", vina.opencl_path,
    ]

    outcome = _run_docking_subprocess(
        command, "Vina-GPU", "Writing ligand", protein, ligand_pdbqt_path
    )

    if outcome is None:
        logger.warning("Falling back to CPU Vina...")
        return run_vina(protein, ligand_pdbqt_path, config_file, protein_file)

    best_affinity, log = outcome

    logger.info(
        f"Process {os.getpid()} finished Vina-GPU docking "
        f"| Vina-GPU affinity for current ligand: {best_affinity}"
    )

    return best_affinity, log

def dock_ligand(protein, ligand_pdbqt_path, config_file, search_depth):
    """Dock one prepared ligand; the best affinity, or None if docking failed.

    Runs in-process: Vina-GPU itself parallelizes via its own --thread flag
    (vina.gpu_threads), so a worker pool would only add fork/IPC overhead.
    """

    start_time = time.time()

    # Latest docking log of this process, for inspection only (per pid so that
    # parallel workers never clobber each other; outside the source tree).
    log_path = f"{active().paths.result_dir}/{protein}_pdbqt/last_docking_{os.getpid()}.txt"

    protein_file = receptor_path(protein)

    if not os.path.exists(protein_file):
        logger.error(f"RECEPTOR NOT FOUND | expected={protein_file}")
        return None

    try:
        affinity, log_text = run_vinagpu(
            protein, ligand_pdbqt_path, config_file, protein_file, search_depth
        )
    except Exception as e:
        logger.error(f"DOCKING FAILED | exception={e}")
        return None

    # Save current docking log for inspection only
    if log_text:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as log:
            log.write(log_text)

    time_taken = time.time() - start_time

    if affinity is not None:
        best_affinity = float(affinity)
        logger.info(f"min affinity is {best_affinity}, docking time taken {time_taken}")
        return best_affinity

    logger.warning(
        f"No valid docking affinities were obtained | docking_time_taken={time_taken}"
    )
    return None

def docking_score(protein, smile_string, search_depth):
    """Docking affinity (kcal/mol, lower = better) of a molecule, or
    FAILED_DOCKING_SCORE. `search_depth` is the Vina-GPU search depth."""

    config_file = f"{active().paths.proteins_dir}/{protein}/{protein}_box.txt"

    ligand_pdbqt_path, ligand_sdf_path = ligand_paths(protein, smile_string)

    try:
        # Prepare ligand
        prepare_ligand(protein, smile_string, ligand_pdbqt_path, ligand_sdf_path)

        # todo: run_vinagpu() already falls back to run_vina() internally on
        # failure (see above) - check whether that's still the intended
        # policy, or whether GPU/CPU docking should be invoked separately.
        # Dock ligand
        best_affinity = dock_ligand(protein, ligand_pdbqt_path, config_file, search_depth)

        # Both GPU and CPU failed
        if best_affinity is None:
            logger.error(
                f"DOCKING FAILED | protein={protein} smiles={smile_string} "
                f"| GPU and CPU docking did not produce a valid affinity "
                f"| applying penalty affinity={FAILED_DOCKING_SCORE}"
            )
            return FAILED_DOCKING_SCORE

        return best_affinity

    # Ligand preparation or unexpected failure
    except Exception as e:
        logger.error(
            f"DOCKING PIPELINE EXCEPTION | protein={protein} smiles={smile_string} "
            f"| exception={e} | applying penalty affinity={FAILED_DOCKING_SCORE}"
        )
        return FAILED_DOCKING_SCORE

    # Always clean temporary ligand files (also when preparation failed half-way)
    finally:
        for path, kind in ((ligand_pdbqt_path, "PDBQT"), (ligand_sdf_path, "SDF")):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError as e:
                    logger.warning(f"Could not remove {kind}: {e}")


class VinaScorer(Scorer):
    """Docks the state's molecule against `protein` with `search_depth`
    (Vina exhaustiveness / Vina-GPU search depth)."""

    name = "vina"
    maximize = False
    # Temporary ligand files are unique per call, so several processes may dock concurrently (the GPU/CPU is shared, though).
    kind = WORKER
    failure_value = FAILED_DOCKING_SCORE

    def __init__(self, protein, search_depth=None):
        """`search_depth` None = the `search_depth` of the active config."""
        self.protein = protein
        self.search_depth = search_depth if search_depth is not None else active().search_depth
        self._inputs_digest = None

    def inputs_digest(self):
        """Short digest of the box and receptor files the docking uses, so that a
        persistent score cache never serves scores of a different binding site.
        Computed once per scorer."""
        if self._inputs_digest is None:
            digest = hashlib.sha1()
            base = f"{active().paths.proteins_dir}/{self.protein}"
            for path in (f"{base}/{self.protein}_box.txt", receptor_path(self.protein)):
                try:
                    with open(path, "rb") as f:
                        digest.update(f.read())
                except OSError:
                    digest.update(b"missing:" + os.path.basename(path).encode())
            self._inputs_digest = digest.hexdigest()[:12]
        return self._inputs_digest

    def cache_key_params(self):
        return (self.protein, self.search_depth, self.inputs_digest())

    def score(self, state) -> float:
        try:
            return docking_score(self.protein, state.to_smiles(), self.search_depth)
        except Exception:
            logger.exception("Docking error")
            return FAILED_DOCKING_SCORE
