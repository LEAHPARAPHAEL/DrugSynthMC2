"""Candidate generation: independent NMCS searches in a pool of processes, and random playouts for round 0.

A search's scorers are built when the search starts, so a worker uses the surrogate version that was newest then; the
pool of a round is created after the previous round's training and closed before the next one, so inside a round
every search sees the same version. Workers run their search serially (`workers: 1`: a daemonic worker cannot start a
pool, and the surrogate is scored in the search's own process anyway).
"""

import contextlib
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
from scoring.registry import ScorerContext, make_scorer
from search.base import make_search, new_state, playout, setup_process
from learning.store import ModelStore
from search.lockstep import lockstep_playouts
from search.policy import Policy, encode_sequence, sample_playout, sequence_logprobs
from settings.config import active
from utils.smiles_utils import get_valid_smiles

logger = logging.getLogger(__name__)

_cache = None            # score cache of this worker process
_sampler = None          # (scorer, policy, policy version) of this worker's sampling tasks, built by the first task

STALL_MARGIN = 300       # seconds beyond the search timeout without any finished search before the pool counts as broken
MAX_POOL_ATTEMPTS = 3    # a lost worker costs its search; the missing searches are re-run in a new pool this many times


def task_seed(seed, round_number, index):
    """Seed of one search: a function of (seed, round, index), None when the campaign is unseeded."""
    return None if seed is None else (seed * 1_000_003 + round_number * 10_007 + index) % 2**32


def search_config(config):
    """The configuration the searches of a round run with: serial inside the worker, no checkpoints."""
    return dataclasses.replace(config, workers=1, checkpoint=False)


@contextlib.contextmanager
def _worker_threads(config):
    """The environment the pool's processes start with: one math-library thread per worker (`net` / `surrogate` `predict_threads` when
    larger). With the default (all cores per process: torch 6, BLAS 12) eight workers oversubscribed the machine and every search took
    3 times as long (measured 2026-12-14: 8 concurrent episodes 12-36 s against 3-16 s with one thread). Restored afterwards, so the
    oracles' subprocesses started later keep the parent's environment."""
    threads = str(max(config.net.predict_threads, config.surrogate.predict_threads, 1))
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    saved = {n: os.environ.get(n) for n in names}
    os.environ.update({n: threads for n in names})
    try:
        yield
    finally:
        for n, v in saved.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v


def _init_cuda(config):
    """Create the CUDA context one process at a time: with eight workers doing it at once one crashed in libcuda
    (2026-12-11, WSL2) and a pool never finishes a task of a dead worker."""
    wanted = ((config.surrogate.predict_device == "cuda" and "surrogate" in config.used_scorers())
              or ((config.net.use or config.policy.model == "network") and config.net.predict_device == "cuda"))
    if not wanted:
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
    """One search; returns its result molecule, its harvest and (with `policy.use`) the moves that built them, keyed by
    canonical SMILES. Never raises (a failed search is counted, not fatal)."""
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
        result = get_valid_smiles(state) if state.terminal() else None
        sequences = {}
        if config.policy.use:
            sequences = {canonical(s): moves for s, moves in search.harvest_sequences().items()}
            if result:
                sequences[canonical(result)] = encode_sequence(state.seq)
        return {"index": index, "result": result, "harvest": harvest, "sequences": sequences, "seconds": time.time() - start,
                "samples": getattr(search, "samples", []) if config.net.use else []}
    except Exception as error:
        logger.exception("search %d failed", index)
        return {"index": index, "result": None, "harvest": [], "sequences": {}, "error": repr(error)[:300],
                "seconds": time.time() - start}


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
        with _worker_threads(config):                          # the workers start inside the pool's constructor
            pool = get_context("spawn").Pool(min(workers, len(pending)), _init_worker, (search_config(config),))
        with pool:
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
    results = sorted((done.get(i) or {"index": i, "result": None, "harvest": [], "sequences": {}, "error": "worker lost",
                                                       "seconds": 0.0}
                      for i in range(count)), key=lambda r: r["index"])
    failed = sum(1 for r in results if not r.get("ok", r["result"] is not None or bool(r["harvest"])))
    if failed == len(results):
        raise RuntimeError(f"all {len(results)} searches of round {round_number} failed: {results[0].get('error')}")
    return results, {"searches": count, "searches_failed": failed, "pool_restarts": restarts,
                     "search_seconds_mean": sum(r["seconds"] for r in results) / count,
                     "search_seconds_max": max(r["seconds"] for r in results),
                     "searches_cut": sum(1 for r in results if config.timeout and r["seconds"] >= config.timeout - 5)}


def run_searches(config, round_number, count, workers):
    """`count` independent searches. Returns (candidates, sequences, stats): the distinct canonical molecules (results
    first, then harvests, in search order), the moves that built them ({SMILES: moves}, only with `policy.use`) and the
    counts the report shows."""
    results, stats = _run_pool(config, round_number, count, workers)
    finals = list(dict.fromkeys(c for c in (canonical(r["result"]) for r in results if r["result"]) if c))
    harvested = (c for c in (canonical(s) for r in results for s in r["harvest"]) if c)
    stats["results"] = len(finals)                       # the first `results` candidates are the searches' own molecules
    sequences = {}
    for r in results:
        for smiles, moves in r["sequences"].items():
            sequences.setdefault(smiles, moves)
    if config.net.use:                                   # the PUCT searches' nodes: the training data of the network
        from learning.netpolicy import save_samples
        samples = [s for r in results for s in r.get("samples", [])]
        save_samples(config.run_path(config.paths.net_dir), round_number, samples)
        stats["net_samples_recorded"] = len(samples)
    return list(dict.fromkeys(finals + list(harvested))), sequences, stats


def run_search_groups(config, round_number, count, workers):
    """Like `run_searches`, but keeps the searches apart: (groups, stats), one list of distinct canonical molecules per
    search (its result first, then its harvest). For the offline surrogate test, which holds out whole searches."""
    results, stats = _run_pool(config, round_number, count, workers)
    return [list(dict.fromkeys(c for c in map(canonical, ([r["result"]] if r["result"] else []) + r["harvest"]) if c))
            for r in results], stats


def random_playouts(config, count):
    """Round 0: up to `count` distinct molecules from random (n-gram / prior guided when heuristic_weight > 0) playouts.
    Returns (molecules, sequences): the moves that built them ({SMILES: moves}, only with `policy.use` or `net.use`)."""
    if config.seed is not None:
        random.seed(task_seed(config.seed, 0, 0))
    record = config.policy.use or config.net.use         # the moves train the persistent policy / pre-train the network
    found = {}
    for _ in range(3 * count):
        if len(found) >= count:
            break
        state = playout(new_state(), config.heuristic_weight)
        smiles = get_valid_smiles(state) if state.terminal() else None
        if smiles and smiles not in found:
            found[smiles] = encode_sequence(state.seq) if record else None
    return list(found), ({s: moves for s, moves in found.items() if moves} if record else {})


def _sampler_for(config):
    """The scorer, the persistent policy and its version, built once per worker (the pool of a round sees one version)."""
    global _sampler
    if _sampler is None:
        scorer = make_scorer(config.sample.scorer, ScorerContext(protein=config.protein, search_depth=config.search_depth))
        policy, version = Policy(), None
        if config.policy.use:
            store = ModelStore(config.run_path(config.paths.policy_dir))
            version = store.latest()
            if version is not None:
                stored = store.load(version)
                if config.policy.model == "network":
                    stored.set_runtime(config.net)
                    policy = stored                         # a PolicyValueModel: sampled in lockstep
                else:
                    policy = Policy(stored.w)
        _sampler = (scorer, policy, version)
    return _sampler


def _sample_playouts(config, policy, rng):
    """(terminal states, (log p under the sampling policy, log p under the prior) of each, mean entropy) of `sample.chunk` playouts:
    one at a time with the GNRPA tables, or all together in lockstep with a policy network (one network call per move step)."""
    states, logps, entropy = [], [], 0.0
    if isinstance(policy, Policy):
        for _ in range(config.sample.chunk):
            state = new_state()
            played, h = sample_playout(state, policy, config.sample, config.heuristic_weight, rng)
            if state.terminal():
                states.append(state)
                logps.append(sequence_logprobs(played, policy, config.sample.epsilon))
                entropy += h
    else:
        from learning.policy_net import corrector
        for play in lockstep_playouts(config.sample.chunk, corrector(policy), config.heuristic_weight, config.sample.epsilon, rng):
            states.append(play.state)
            logps.append((play.logp, play.logp0))
            entropy += play.mean_entropy()
    return states, logps, entropy


def _run_sample_chunk(task):
    """`sample.chunk` playouts from the persistent policy, scored together with `sample.scorer`. Returns the valid ones as
    (canonical SMILES, reward, log p under the sampling policy, log p under the prior, encoded moves). Never raises."""
    index, seed = task
    start = time.time()
    try:
        config = active()
        scorer, policy, version = _sampler_for(config)
        rng = random.Random(seed)
        states, logps, entropy = _sample_playouts(config, policy, rng)
        raws = _cache.score_many(scorer, states) if states else []
        items = []
        for state, (logp, logp0), raw in zip(states, logps, raws):
            smiles = get_valid_smiles(state)
            if smiles and not scorer.is_failure(raw):
                items.append((canonical(smiles), float(raw), logp, logp0, encode_sequence(state.seq)))
        return {"index": index, "ok": True, "items": items, "entropy": entropy / max(len(states), 1), "policy_version": version,
                "seconds": time.time() - start, "result": None, "harvest": []}
    except Exception as error:
        logger.exception("sampling chunk %d failed", index)
        return {"index": index, "ok": False, "items": [], "error": repr(error)[:300], "seconds": time.time() - start,
                "result": None, "harvest": []}


def run_sample(config, round_number, workers):
    """`algorithm: sample`: the pool of `sample.playouts` playouts of a round. Returns (candidates, sequences, behaviour, stats):
    the best `sample.shortlist` distinct molecules by reward (best first) followed by `sample.pool_random` random others (the first
    `stats["results"]` are the shortlist), the moves that built them, {SMILES: [log p, log p0]} (their probability under the
    sampling policy and under the prior) and the counts the report shows."""
    sc = config.sample
    chunks = -(-sc.playouts // sc.chunk)
    results, stats = _run_pool(config, round_number, chunks, workers, run_task=_run_sample_chunk)
    pool = {}
    for r in results:
        for smiles, reward, logp, logp0, moves in r["items"]:
            pool.setdefault(smiles, (reward, logp, logp0, moves))
    ranked = sorted(pool, key=lambda smiles: -pool[smiles][0])
    shortlist = ranked[:sc.shortlist]
    rest = ranked[sc.shortlist:]
    rng = random.Random(task_seed(config.seed, round_number, 10**6))
    extra = rng.sample(rest, min(sc.pool_random, len(rest)))
    candidates = shortlist + extra
    rewards = [pool[s][0] for s in ranked]
    stats.update(playouts=sum(len(r["items"]) for r in results), distinct=len(pool), results=len(shortlist), pool_random=len(extra),
                 pool_reward_mean=sum(rewards) / len(rewards) if rewards else None,
                 shortlist_reward_mean=sum(pool[s][0] for s in shortlist) / len(shortlist) if shortlist else None,
                 sample_entropy=sum(r["entropy"] for r in results if r["ok"]) / max(sum(1 for r in results if r["ok"]), 1),
                 policy_version=next((r["policy_version"] for r in results if r.get("policy_version") is not None), None))
    sequences = {s: pool[s][3] for s in candidates} if config.policy.use else {}
    behaviour = {s: [pool[s][1], pool[s][2]] for s in candidates}
    return candidates, sequences, behaviour, stats
