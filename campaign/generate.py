"""Candidate generation: independent NMCS searches in a pool of processes, and random playouts for round 0.

A search's scorers are built when the search starts, so a worker uses the surrogate version that was newest then; the
pool of a round is created after the previous round's training and closed before the next one, so inside a round
every search sees the same version. Workers run their search serially (`workers: 1`: a daemonic worker cannot start a
pool, and the surrogate is scored in the search's own process anyway).
"""

import dataclasses
import logging
import multiprocessing
import os
import random
import signal
import tempfile
import time
from multiprocessing import get_context

from learning.buffer import canonical
from scoring.cache import ScoreCache
from scoring.registry import ScorerContext
from search.base import make_search, new_state, playout, setup_process
from settings.config import active
from utils.smiles_utils import get_valid_smiles

logger = logging.getLogger(__name__)

_cache = None            # score cache of this worker process

STALL_MARGIN = 300       # seconds beyond the search timeout without any finished search before the pool counts as broken
MAX_POOL_ATTEMPTS = 3    # a lost worker costs its search; the missing searches are re-run in a new pool this many times


def task_seed(seed, round_number, index):
    """Seed of one search: a function of (seed, round, index), None when the campaign is unseeded."""
    return None if seed is None else (seed * 1_000_003 + round_number * 10_007 + index) % 2**32


def search_config(config):
    """The configuration the searches of a round run with: serial inside the worker, no checkpoints."""
    return dataclasses.replace(config, workers=1, checkpoint=False)


def _init_cuda(config):
    """Create the CUDA context one process at a time: with eight workers doing it at once one crashed in libcuda
    (2026-12-11, WSL2) and a pool never finishes a task of a dead worker."""
    if config.surrogate.predict_device != "cuda" or "surrogate" not in config.used_scorers():
        return
    import fcntl
    import torch
    with open(os.path.join(tempfile.gettempdir(), "dsmc_cuda_init.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.zeros(1, device="cuda")


def _init_worker(config):
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)       # only the main process reacts to SLURM's warning
    global _cache
    setup_process(config)
    _init_cuda(config)
    _cache = ScoreCache()


def _run_search(task):
    """One search; returns its result molecule and its harvest. Never raises (a failed search is counted, not fatal)."""
    index, seed = task
    start = time.time()
    try:
        if seed is not None:
            random.seed(seed)
        config = active()
        ctx = ScorerContext(protein=config.protein, search_depth=config.search_depth)
        search = make_search(config, ctx, "", _cache)           # empty job name = no trace files
        state = search.run(new_state())
        harvest = [s for s, _ in search.harvest_list()] if hasattr(search, "harvest_list") else []
        return {"index": index, "result": get_valid_smiles(state) if state.terminal() else None, "harvest": harvest,
                "seconds": time.time() - start}
    except Exception as error:
        logger.exception("search %d failed", index)
        return {"index": index, "result": None, "harvest": [], "error": repr(error)[:300], "seconds": time.time() - start}


def _run_pool(config, round_number, count, workers, run_task=_run_search, patience=None):
    """The outcomes of `count` independent searches, in search order, and the counts the report shows.
    A worker that dies (a crash in a driver library) never finishes its task and a plain pool would wait for it
    forever: when no search finishes for `patience` seconds (default: the search timeout + STALL_MARGIN) the pool is
    thrown away and the searches that are still missing run again in a new one (`MAX_POOL_ATTEMPTS` times; a search
    that is lost every time counts as failed)."""
    tasks = [(i, task_seed(config.seed, round_number, i)) for i in range(count)]
    patience = patience if patience is not None else config.timeout + STALL_MARGIN
    done, restarts = {}, 0
    while True:
        pending = [t for t in tasks if t[0] not in done]
        with get_context("spawn").Pool(min(workers, len(pending)), _init_worker, (search_config(config),)) as pool:
            outcomes = pool.imap_unordered(run_task, pending)
            try:
                for _ in pending:
                    outcome = outcomes.next(timeout=patience)
                    done[outcome["index"]] = outcome
            except multiprocessing.TimeoutError:
                restarts += 1
                logger.error("no search finished for %d s: a worker probably died; %d of %d searches are missing (pool restart %d)",
                             patience, len(tasks) - len(done), len(tasks), restarts)
        if len(done) == len(tasks) or restarts >= MAX_POOL_ATTEMPTS:
            break
    results = sorted((done.get(i) or {"index": i, "result": None, "harvest": [], "error": "worker lost", "seconds": 0.0}
                      for i in range(count)), key=lambda r: r["index"])
    failed = sum(1 for r in results if r["result"] is None and not r["harvest"])
    if failed == len(results):
        raise RuntimeError(f"all {len(results)} searches of round {round_number} failed: {results[0].get('error')}")
    return results, {"searches": count, "searches_failed": failed, "pool_restarts": restarts,
                     "search_seconds_mean": sum(r["seconds"] for r in results) / count,
                     "search_seconds_max": max(r["seconds"] for r in results),
                     "searches_cut": sum(1 for r in results if config.timeout and r["seconds"] >= config.timeout - 5)}


def run_searches(config, round_number, count, workers):
    """`count` independent searches. Returns (candidates, stats): the distinct canonical molecules (results first, then
    harvests, in search order) and the counts the report shows."""
    results, stats = _run_pool(config, round_number, count, workers)
    finals = list(dict.fromkeys(c for c in (canonical(r["result"]) for r in results if r["result"]) if c))
    harvested = (c for c in (canonical(s) for r in results for s in r["harvest"]) if c)
    stats["results"] = len(finals)                       # the first `results` candidates are the searches' own molecules
    return list(dict.fromkeys(finals + list(harvested))), stats


def run_search_groups(config, round_number, count, workers):
    """Like `run_searches`, but keeps the searches apart: (groups, stats), one list of distinct canonical molecules per
    search (its result first, then its harvest). For the offline surrogate test, which holds out whole searches."""
    results, stats = _run_pool(config, round_number, count, workers)
    return [list(dict.fromkeys(c for c in map(canonical, ([r["result"]] if r["result"] else []) + r["harvest"]) if c))
            for r in results], stats


def random_playouts(config, count):
    """Round 0: up to `count` distinct molecules from random (n-gram guided when heuristic_weight > 0) playouts."""
    if config.seed is not None:
        random.seed(task_seed(config.seed, 0, 0))
    found = {}
    for _ in range(3 * count):
        if len(found) >= count:
            break
        state = playout(new_state(), config.heuristic_weight)
        smiles = get_valid_smiles(state) if state.terminal() else None
        if smiles:
            found[smiles] = None
    return list(found)
