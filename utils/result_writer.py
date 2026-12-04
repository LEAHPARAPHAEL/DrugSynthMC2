"""Append-only result/trace files: <result_dir>/<name>.csv (`paths.result_dir`, default result/).

One line-buffered handle per file stays open for the life of the process (opening
the file for every line used to dominate the tracing of a search). Appending with
O_APPEND semantics keeps lines from several processes from interleaving.
"""

import atexit
import logging
import os

from settings.config import active

logger = logging.getLogger(__name__)

_handles = {}


def writeline(line: str, name: str):
    """Append `line` (should end with a newline) to result/<name>.csv."""
    if not name:
        return
    path = os.path.abspath(os.path.join(active().paths.result_dir, f"{name}.csv"))
    try:
        handle = _handles.get(path)
        if handle is None or handle.closed:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # "a" creates the file when missing (no exists()-then-"w" race);
            # buffering=1 flushes after every newline, so a killed job loses nothing.
            handle = _handles[path] = open(path, "a", buffering=1)
        handle.write(line)
    except OSError:
        logger.exception("Error writing to file")


def close_all():
    """Close every open result file (also runs at exit; tests call it before
    deleting result/)."""
    for handle in _handles.values():
        try:
            handle.close()
        except OSError:
            pass
    _handles.clear()


atexit.register(close_all)
