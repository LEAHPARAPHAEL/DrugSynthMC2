"""Shared save/load file mechanics for DSMC's checkpoints.

Each checkpoint consumer (NMCS search state, outer-run molecule
counters) keeps its own data shape, serializer, and logging; this
only centralizes what was duplicated between them: atomic writes,
the version stamp/check, and "no checkpoint file yet" handling.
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

from dsmc.constants import CHECKPOINT_DIR, CHECKPOINT_VERSION, NMCS_CHECKPOINT_DIR_ENV_VAR

logger = logging.getLogger(__name__)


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
    """Shared save/load/refresh logic for the NMCS-family search algorithms
    (revNMCS, LazyNMCSv3, NRPA), whose stack-based resumable searches all
    checkpoint the same way and only disagree on *what extra state* goes
    in the payload.

    A subclass must:
      - call self._init_checkpoint_state() from __init__
      - set self.registerName and self.start_time itself (unchanged)
      - set class attributes _checkpoint_suffix (filename suffix, e.g.
        "nmcs_checkpoint") and _checkpoint_log_label (e.g. "NMCS")
      - implement _checkpoint_extra_fields(stack, *args) -> dict and
        _restore_extra_fields(data) -> None for its own algorithm-specific
        state (best-score-so-far, pruning stats, etc.)
      - optionally override _checkpoint_extra_log_lines(stack) -> list[str]
        to add lines to the "checkpoint saved" log message

    _checkpoint_if_needed() itself is NOT provided here: each algorithm
    module signals a pending checkpoint via its own module-level
    `_checkpoint_requested` flag (set by that module's request_checkpoint(),
    which run_search.py calls on the imported method module from a signal
    handler that has no handle to the live search instance). That flag has
    to stay module-scoped, so the few lines that check/clear it are left in
    each method module rather than forced in here.
    """

    _checkpoint_suffix = "checkpoint"
    _checkpoint_log_label = "Search"

    def _init_checkpoint_state(self):
        self._checkpoint = None
        self.checkpoint_active = False
        self.last_checkpoint_time = 0.0

    def _get_checkpoint(self):
        if self._checkpoint is None:
            checkpoint_dir = os.environ.get(NMCS_CHECKPOINT_DIR_ENV_VAR, CHECKPOINT_DIR)
            # registerName is "<protein>_<date>/l<level>_r<run>[...]": keep every
            # part (flattening the "/") so different proteins/dates/methods
            # running from the same directory never share a checkpoint file.
            base = self.registerName.replace("/", "_").replace(os.sep, "_")
            path = os.path.join(checkpoint_dir, f"{base}_{self._checkpoint_suffix}.pkl")
            self._checkpoint = Checkpoint(path, version=CHECKPOINT_VERSION, serializer="pickle")
        return self._checkpoint

    @property
    def checkpoint_path(self):
        return self._get_checkpoint().path

    def _checkpoint_extra_log_lines(self, stack):
        return []

    def save_checkpoint(self, stack, *args):

        checkpoint = self._get_checkpoint()
        elapsed = time.time() - self.start_time
        data = {
            "register_name": self.registerName,
            "stack": stack,
            # Preserve total elapsed time across chained jobs
            "elapsed": elapsed,
            # Preserve stochastic search sequence
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state() if np is not None else None,
            "saved_at": time.time(),
        }
        data.update(self._checkpoint_extra_fields(stack, *args))
        checkpoint.save(data)
        self.last_checkpoint_time = time.time()
        log_lines = [
            f"{self._checkpoint_log_label} checkpoint saved",
            f"File: {checkpoint.path}",
            f"Elapsed search time: {elapsed:.1f} s",
            f"Active stack depth: {len(stack)}",
        ]
        log_lines.extend(self._checkpoint_extra_log_lines(stack))
        logger.info("\n".join(log_lines))

    def load_checkpoint(self):

        checkpoint = self._get_checkpoint()
        data = checkpoint.load()
        if data is None:
            return None
        logger.info(
            f"{self._checkpoint_log_label} checkpoint found\n"
            f"Loading: {checkpoint.path}"
        )
        if data.get("register_name") != self.registerName:
            raise RuntimeError(
                "Checkpoint register name does not match "
                f"current run.\n"
                f"Checkpoint: {data.get('register_name')}\n"
                f"Current:    {self.registerName}"
            )
        elapsed = data.get("elapsed", 0.0)
        self._restore_extra_fields(data)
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
