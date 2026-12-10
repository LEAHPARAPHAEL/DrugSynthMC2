"""The Oracle interface: SMILES in, raw label columns out.

An oracle labels BATCHES of molecules (GPU tools are made for that) and writes every raw column it measures, never a
single "score": the buffer keeps them all and `surrogate.target` picks the one a model learns.
"""

import time
from collections import defaultdict
from contextlib import contextmanager


class OracleError(RuntimeError):
    """The whole batch could not be labelled (tool missing or crashed): a configuration or environment problem.
    A single molecule that fails is not an error, it just gets an empty label."""


class ToolCrash(OracleError):
    """The external tool exited abnormally on this batch (it may work on a smaller one)."""


class Oracle:
    name = "oracle"
    columns = ()                     # the label columns this oracle can write (raw values, direction as the tool gives it)

    def __init__(self):
        self.seconds = defaultdict(float)     # wall-clock per step, for the campaign report

    def label(self, smiles):
        """One dict {column: value} per input SMILES, in order; {} when that molecule could not be labelled."""
        raise NotImplementedError

    def close(self):
        """Release subprocesses and temporary files (safe to call twice)."""

    @contextmanager
    def timed(self, step):
        start = time.time()
        try:
            yield
        finally:
            self.seconds[step] += time.time() - start

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
