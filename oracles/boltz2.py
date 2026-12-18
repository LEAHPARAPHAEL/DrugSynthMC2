"""Boltz-2 as an oracle: co-folding of the protein and the ligand plus the affinity head (the campaign's audit tier).

Slow (about 70-90 s per molecule on the RTX 4060 and about 5 minutes of start-up per `boltz predict` call, which loads two
checkpoints), so it labels the few molecules `audit` picks, not every molecule. One YAML per molecule (`m<i>.yaml`: the
protein with its MSA, the ligand SMILES, an affinity property), ONE `boltz predict` call over the folder, results read from
`boltz_results_inputs/predictions/m<i>/affinity_m<i>.json`. Boltz skips predictions it already has, so a call that dies on one
molecule (out of GPU memory on the largest ligands) is simply run again without that molecule. With `oracle.boltz2.persistent`
the call goes to a worker (`boltz2_worker.py`, in the Boltz environment) that keeps the checkpoints loaded across calls and is
restarted whenever it dies or fails; without it each call is a fresh `boltz predict` process. Columns:
`boltz2_prob` (`affinity_probability_binary`, 0..1, higher = better) and `boltz2_pic50` (6 - `affinity_pred_value`, higher = better).
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile

from oracles.base import Oracle, OracleError
from oracles.worker import WorkerClient, WorkerError

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boltz2_worker.py")

logger = logging.getLogger(__name__)

COLUMNS = ("boltz2_prob", "boltz2_pic50")


def read_query(msa_path):
    """The first record of an a3m file: the protein sequence the alignment was built for."""
    sequence, started = [], False
    with open(msa_path) as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if started:
                    break
                started = True
            elif started and line:
                sequence.append(line)
    if not sequence:
        raise OracleError(f"no sequence in the MSA file {msa_path}")
    return "".join(sequence)


class Boltz2Oracle(Oracle):
    name = "boltz2"
    columns = COLUMNS

    def __init__(self, protein, config):
        super().__init__()
        self.settings, self.work_dir, self.keep = config.oracle.boltz2, config.oracle.work_dir, config.oracle.keep_files
        s = self.settings
        self.binary = os.path.expanduser(s.binary)
        self.msa = os.path.abspath(config.run_path(s.msa))
        if not os.path.isfile(self.binary):
            raise OracleError(f"Boltz-2 binary not found: {self.binary} (oracle.boltz2.binary)")
        if (s.use_msa or not s.sequence) and not os.path.isfile(self.msa):
            raise OracleError(f"Boltz-2 MSA file not found: {self.msa} (oracle.boltz2.msa; see evaluation/surrogates/CLAUDE.md)")
        self.sequence = s.sequence or read_query(self.msa)
        self.chunk = s.chunk                                   # `campaign.label` writes the buffer after every chunk
        self.client = None
        if s.persistent:
            python = os.path.expanduser(s.worker_python) or os.path.join(os.path.dirname(self.binary), "python")
            self.client = WorkerClient([python, WORKER], s.timeout, name="Boltz-2", restart_on_error=True)

    # ---------------------------------------------------------------------------------------------- input
    def _write_inputs(self, directory, smiles):
        os.makedirs(os.path.join(directory, "inputs"))
        for i, smi in enumerate(smiles):
            with open(os.path.join(directory, "inputs", f"m{i}.yaml"), "w") as f:
                f.write("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: " + self.sequence + "\n"
                        f"      msa: {self.msa if self.settings.use_msa else 'empty'}\n  - ligand:\n      id: B\n      smiles: '{smi}'\n"
                        "properties:\n  - affinity:\n      binder: B\n")

    def _arguments(self, directory):
        """The arguments of `boltz predict`."""
        s = self.settings
        command = [os.path.join(directory, "inputs"), "--out_dir", os.path.join(directory, "boltz"),
                   "--cache", os.path.expanduser(s.cache), "--recycling_steps", str(s.recycling_steps),
                   "--diffusion_samples", str(s.diffusion_samples), "--seed", str(s.seed)]
        if s.no_kernels:
            command.append("--no_kernels")
        for flag, value in (("--sampling_steps", s.sampling_steps), ("--sampling_steps_affinity", s.sampling_steps_affinity),
                            ("--diffusion_samples_affinity", s.diffusion_samples_affinity)):
            if value is not None:
                command += [flag, str(value)]
        return command

    # --------------------------------------------------------------------------------------------- output
    def _read(self, directory, index):
        path = os.path.join(directory, "boltz", "boltz_results_inputs", "predictions", f"m{index}", f"affinity_m{index}.json")
        if not os.path.isfile(path):
            return None
        try:
            with open(path) as f:
                data = json.load(f)
            return {"boltz2_prob": float(data["affinity_probability_binary"]), "boltz2_pic50": 6.0 - float(data["affinity_pred_value"])}
        except (ValueError, KeyError, TypeError, OSError):
            return None

    # --------------------------------------------------------------------------------------------- label
    def label(self, smiles):
        smiles = list(smiles)
        rows = [{} for _ in smiles]
        if not smiles:
            return rows
        directory = tempfile.mkdtemp(prefix="boltz2_", dir=self.work_dir or None)
        try:
            self._write_inputs(directory, smiles)
            with self.timed("boltz2"):
                self._run(directory, smiles, rows)
            logger.info("boltz2: labelled %d of %d molecules", sum(1 for r in rows if r), len(smiles))
            return rows
        finally:
            if not self.keep:
                shutil.rmtree(directory, ignore_errors=True)

    def _run(self, directory, smiles, rows):
        """Call Boltz until every molecule has a result or was given up. A call that crashed without any new result gave
        up on the first molecule without one (Boltz works through the inputs in order): the others are run again."""
        pending = list(range(len(smiles)))
        log = os.path.join(directory, "boltz.log")
        while pending:
            code = self._call(directory, log)
            for i in pending:
                rows[i] = self._read(directory, i) or {}
            left = [i for i in pending if not rows[i]]
            if not left:
                return
            if len(left) == len(pending):                          # no progress
                if code is None:
                    raise OracleError(f"Boltz-2 gave no result in {self.settings.timeout:g} s (log: {log})")
                if code == 0:
                    logger.warning("boltz2: no affinity for %d molecules (log: %s)", len(left), log)
                    return
                self._give_up(directory, left[0], smiles, log)
                left = left[1:]
            elif code == 0:                                        # it finished and skipped these
                logger.warning("boltz2: no affinity for %d molecules (log: %s)", len(left), log)
                return
            pending = left

    def _call(self, directory, log):
        """One `boltz predict` call; its exit code (0 = it finished), None after a timeout."""
        arguments = self._arguments(directory)
        if self.client is not None:
            try:
                self.client.call({"args": arguments})
                return 0
            except WorkerError as error:
                with open(log, "a") as handle:
                    handle.write(str(error) + "\n")
                return None if error.timed_out else 1
        with open(log, "a") as handle:
            try:
                return subprocess.run([self.binary, "predict"] + arguments, stdout=handle, stderr=subprocess.STDOUT,
                                      timeout=self.settings.timeout).returncode
            except subprocess.TimeoutExpired:
                return None
            except OSError as error:
                raise OracleError(f"cannot run Boltz-2: {error}") from error

    def close(self):
        if self.client is not None:
            self.client.close()
        super().close()

    def _give_up(self, directory, index, smiles, log):
        logger.warning("boltz2 fails on %s (see %s); the other molecules are run again", smiles[index], log)
        os.remove(os.path.join(directory, "inputs", f"m{index}.yaml"))
