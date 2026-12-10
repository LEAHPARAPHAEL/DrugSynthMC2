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


def run_robust(run, names, tool, cleanup=None):
    """`run(names)` for a batch of ligand names; a `ToolCrash` splits the batch in halves and retries them (Uni-Dock
    segfaults on some mixes of ligand sizes that each dock fine alone, seen 2026-12-10). Returns the names that got no
    result: a ligand that crashes alone (`cleanup(name)` removes what it may have left). A crash of EVERY ligand of a batch
    of several is an environment fault: the caller sees it as the whole list failing."""
    import logging

    log = logging.getLogger(__name__)
    try:
        run(names)
        return []
    except ToolCrash as crash:
        if len(names) == 1:
            log.warning("%s crashes on %s: %s", tool, names[0], str(crash)[:100])
            if cleanup:
                cleanup(names[0])
            return list(names)
        log.warning("%s crashed on %d ligands (%s); retrying in two halves", tool, len(names), str(crash)[:60])
        middle = len(names) // 2
        return run_robust(run, names[:middle], tool, cleanup) + run_robust(run, names[middle:], tool, cleanup)
