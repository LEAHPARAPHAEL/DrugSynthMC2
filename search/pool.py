"""The process-wide worker pool of the searches (NMCS leaf scoring, estimate
batches, sibling sub-searches; NRPA playout batches).

One "spawn" pool is created on first use and reused for every molecule, so each
worker loads AiZynthFinder once and keeps its own score cache. "spawn", not the
platform default (Linux's is "fork", unsafe to mix with AiZynthFinder's
native-library state (numpy/onnxruntime) if it is already loaded in the parent
at fork time; spawn starts each worker clean). Workers are daemonic, so they
cannot start pools of their own: code running in a worker is serial.
"""

import atexit
import signal
import time
from multiprocessing import get_context

from scoring.cache import ScoreCache
from search.base import setup_process
from settings.config import active

_pool = None
_pool_key = None
_worker_cache = None      # only set inside a worker process


def _init_worker(persist_dir, config):
    # "spawn" workers start with default signal dispositions, and the default
    # for SIGUSR1 is to terminate. Slurm may deliver USR1 to every process of
    # the job; only the main process handles it (run_search.handle_usr1).
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    global _worker_cache
    setup_process(config)   # same paths, backend settings, game rules and n-grams as the parent
    _worker_cache = ScoreCache(persist_dir)


def worker_cache():
    """The score cache of this worker process (None in the main process)."""
    return _worker_cache


def worker_score(scorer, state):
    """Raw score and seconds spent, through the worker's cache (which is shared
    across molecules, and across processes when the persistent cache is on)."""
    start = time.perf_counter()
    if _worker_cache is None:
        raw = scorer.score(state)
    else:
        raw = _worker_cache.score(scorer, state)
    return raw, time.perf_counter() - start


def get_pool(size, persist_dir=None):
    """The shared pool of `size` workers (re-created if the size, the persistent cache
    directory or the active configuration changes). The workers start with the active
    configuration of the calling process."""
    global _pool, _pool_key
    config = active()
    key = (size, persist_dir, config)
    if _pool is not None and _pool_key != key:
        close_pool()
    if _pool is None:
        _pool = get_context("spawn").Pool(
            processes=size, initializer=_init_worker, initargs=(persist_dir, config))
        _pool_key = key
        atexit.register(close_pool)
    return _pool


def close_pool():
    global _pool, _pool_key
    if _pool is not None:
        _pool.terminate()
        _pool.join()
        _pool = None
        _pool_key = None
