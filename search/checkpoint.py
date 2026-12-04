"""Shared save/load file mechanics for DSMC's checkpoints.

Each checkpoint consumer (search state, outer-run molecule counters) keeps
its own data shape, serializer, and logging; this only centralizes atomic
writes, the version stamp/check, "no checkpoint file yet" handling, and the
one process-wide "a checkpoint was requested" flag (set from the SIGUSR1
handler in run_search, consumed by whichever search is running).
"""

import json
import logging
import os
import pickle
import random
import time

try:
    import numpy as np
except ImportError:
    np = None

# Checkpoint payload format (SearchCheckpointMixin).
CHECKPOINT_VERSION = 2  # bump if a checkpoint payload's shape changes incompatibly

logger = logging.getLogger(__name__)

_checkpoint_requested = False


def request_checkpoint():
    """Ask the running search to save a checkpoint at its next safe point.
    Only sets a flag, so it is safe to call from a signal handler."""
    global _checkpoint_requested
    _checkpoint_requested = True


def consume_checkpoint_request() -> bool:
    """True once per request (and clears it)."""
    global _checkpoint_requested
    requested = _checkpoint_requested
    _checkpoint_requested = False
    return requested


class Checkpoint:

    def __init__(self, path, version=None, serializer="pickle"):
        self.path = path
        self.version = version
        self.serializer = serializer

    def save(self, data):
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        payload = dict(data)
        if self.version is not None:
            payload["version"] = self.version

        tmp_path = self.path + ".tmp"

        if self.serializer == "json":
            with open(tmp_path, "w") as f:
                json.dump(payload, f)
        else:
            with open(tmp_path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                os.fsync(f.fileno())

        os.replace(tmp_path, self.path)

    def load(self):
        if not os.path.exists(self.path):
            return None

        if self.serializer == "json":
            with open(self.path, "r") as f:
                data = json.load(f)
        else:
            with open(self.path, "rb") as f:
                data = pickle.load(f)

        if self.version is not None and data.get("version") != self.version:
            raise RuntimeError(
                f"Incompatible checkpoint version at {self.path}: "
                f"got {data.get('version')!r}, expected {self.version!r}"
            )

        return data

    def remove(self):
        if os.path.exists(self.path):
            os.remove(self.path)
            return True
        return False


class SearchCheckpointMixin:
    """Shared save/load/refresh logic for the searches (NMCS, NRPA): stack-based
    resumable searches that checkpoint the same way and only differ in the
    algorithm-specific payload.

    A subclass must set `config` (a settings.config.Config), `job_name`, `start_time`, the class attributes
    `_checkpoint_suffix` (filename suffix) and `_checkpoint_log_label`, call
    `_init_checkpoint_state()` from __init__, and implement
    `_checkpoint_payload() -> dict` (its own state besides the stack),
    `_restore_payload(data)` and optionally `_checkpoint_log_lines(stack)`.
    """

    _checkpoint_suffix = "checkpoint"
    _checkpoint_log_label = "Search"

    def _init_checkpoint_state(self):
        self._checkpoint = None
        self.checkpoint_active = False
        self.last_checkpoint_time = 0.0

    def _get_checkpoint(self):
        if self._checkpoint is None:
            checkpoint_dir = self.config.paths.checkpoint_dir
            # job_name is "<protein>_<date>/l<level>_r<run>_<algorithm>": keep
            # every part (flattening the "/") so different proteins / dates /
            # algorithms running from the same directory never share a file.
            base = self.job_name.replace("/", "_").replace(os.sep, "_")
            path = os.path.join(checkpoint_dir, f"{base}_{self._checkpoint_suffix}.pkl")
            self._checkpoint = Checkpoint(path, version=CHECKPOINT_VERSION, serializer="pickle")
        return self._checkpoint

    @property
    def checkpoint_path(self):
        return self._get_checkpoint().path

    def _checkpoint_payload(self):
        return {}

    def _restore_payload(self, data):
        pass

    def _checkpoint_log_lines(self, stack):
        return []

    def _checkpoint_if_needed(self, stack):
        """Call at every safe boundary: saves when SIGUSR1 asked for it, then
        keeps refreshing every `checkpoint_interval` seconds until the job ends."""
        if consume_checkpoint_request():
            logger.info(f"{self._checkpoint_log_label} checkpoint request received\nSaving active search...")
            self.checkpoint_active = True
            self.save_checkpoint(stack)
        elif self.checkpoint_active and time.time() - self.last_checkpoint_time >= self.config.checkpoint_interval:
            self.save_checkpoint(stack)

    def save_checkpoint(self, stack):
        checkpoint = self._get_checkpoint()
        elapsed = time.time() - self.start_time
        data = {
            "job_name": self.job_name,
            "stack": stack,
            # Preserve total elapsed time across chained jobs
            "elapsed": elapsed,
            # Preserve stochastic search sequence
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state() if np is not None else None,
            "saved_at": time.time(),
        }
        data.update(self._checkpoint_payload())
        checkpoint.save(data)
        self.last_checkpoint_time = time.time()
        log_lines = [
            f"{self._checkpoint_log_label} checkpoint saved",
            f"File: {checkpoint.path}",
            f"Elapsed search time: {elapsed:.1f} s",
            f"Active stack depth: {len(stack)}",
        ]
        log_lines.extend(self._checkpoint_log_lines(stack))
        logger.info("\n".join(log_lines))

    def load_checkpoint(self):
        checkpoint = self._get_checkpoint()
        data = checkpoint.load()
        if data is None:
            return None
        logger.info(f"{self._checkpoint_log_label} checkpoint found\nLoading: {checkpoint.path}")
        if data.get("job_name") != self.job_name:
            raise RuntimeError(
                "Checkpoint job name does not match current run.\n"
                f"Checkpoint: {data.get('job_name')}\n"
                f"Current:    {self.job_name}"
            )
        elapsed = data.get("elapsed", 0.0)
        self._restore_payload(data)
        # Continue elapsed time rather than restarting from zero.
        self.start_time = time.time() - elapsed
        if data.get("python_random_state") is not None:
            random.setstate(data["python_random_state"])
        if np is not None and data.get("numpy_random_state") is not None:
            np.random.set_state(data["numpy_random_state"])
        logger.info(
            f"Resuming elapsed time: {elapsed:.1f} s\n"
            f"Restored stack depth: {len(data['stack'])}\n"
            f"{self._checkpoint_log_label} search will continue from checkpoint"
        )
        return data
