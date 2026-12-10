"""Score cache shared by everything that scores in one process, with an optional
persistent layer shared by every process (and every run) that points at the same
directory.

Keyed by (scorer name, scorer parameters, SMILES). Only successful scores of
scorers that are not CHEAP are stored: a failure (1000.0) may be transient, and a cheap
scorer (Lipinskiness) is faster to recompute than to look up. Hit/miss counters
feed the per-molecule log line.

Persistent layer (off unless `persist_dir` is given; `persistent_cache`): every
process appends the scores it computes to its OWN shard
`<persist_dir>/scores_<host>_<pid>.jsonl` (one JSON object per line), so no two
processes ever write the same file; that works on any filesystem, NFS/Lustre
included, unlike SQLite. All shards are read at start-up and the shards of the
other processes are re-read (only their new lines) at most every
`REFRESH_SECONDS` while lookups miss. A torn last line is ignored until it is
complete. The scorer parameters are part of the key (Vina: protein, search depth
and a digest of the box and receptor files; AiZynthFinder: config, stock, policy
and limits), so a changed setup never reads stale values; delete the directory to
start over.
"""

import glob
import json
import logging
import os
import socket
import time

from scoring.base import CHEAP

logger = logging.getLogger(__name__)

REFRESH_SECONDS = 30.0


def _freeze(value):
    """JSON gives lists back; keys need tuples."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


class ScoreCache:
    def __init__(self, persist_dir=None, shard=None):
        self._data = {}
        self.hits = 0
        self.misses = 0
        self.persist_dir = persist_dir
        self.loaded = 0                 # entries read from other shards / earlier runs
        self._own_path = None
        self._own_handle = None
        self._offsets = {}              # shard path -> bytes already consumed
        self._last_refresh = 0.0
        if persist_dir:
            os.makedirs(persist_dir, exist_ok=True)
            shard = shard or f"{socket.gethostname()}_{os.getpid()}"
            self._own_path = os.path.abspath(os.path.join(persist_dir, f"scores_{shard}.jsonl"))
            self._refresh(force=True)
            logger.info(f"Persistent score cache: {persist_dir} ({self.loaded} entries loaded)")

    @staticmethod
    def _key(scorer, smiles):
        return (scorer.name, scorer.cache_key_params(), smiles)

    # ------------------------------------------------------------ persistence
    def _refresh(self, force=False):
        """Read the new complete lines of every shard that is not ours."""
        now = time.monotonic()
        if not force and now - self._last_refresh < REFRESH_SECONDS:
            return
        self._last_refresh = now
        for path in glob.glob(os.path.join(self.persist_dir, "scores_*.jsonl")):
            path = os.path.abspath(path)
            if path == self._own_path and not force:
                continue
            self._read_shard(path)

    def _read_shard(self, path):
        offset = self._offsets.get(path, 0)
        try:
            with open(path, "rb") as f:
                f.seek(offset)
                chunk = f.read()
        except OSError:
            return
        end = chunk.rfind(b"\n") + 1          # only complete lines
        self._offsets[path] = offset + end
        for line in chunk[:end].splitlines():
            try:
                rec = json.loads(line)
                key = (rec["scorer"], _freeze(rec["params"]), rec["smiles"])
                raw = float(rec["raw"])
            except (ValueError, KeyError, TypeError):
                continue                       # damaged line: skip
            if key not in self._data:
                self._data[key] = raw
                self.loaded += 1

    def _append(self, key, raw):
        try:
            if self._own_handle is None:
                self._own_handle = open(self._own_path, "a", buffering=1)
            name, params, smiles = key
            self._own_handle.write(json.dumps(
                {"scorer": name, "params": params, "smiles": smiles, "raw": raw}) + "\n")
        except (OSError, TypeError, ValueError):
            logger.exception("Could not write to the persistent score cache")

    def close(self):
        if self._own_handle is not None:
            self._own_handle.close()
            self._own_handle = None

    # ----------------------------------------------------------------- lookup
    def lookup(self, scorer, smiles):
        """Cached raw score, or None."""
        key = self._key(scorer, smiles)
        cached = self._data.get(key)
        if cached is None and self.persist_dir:
            self._refresh()
            cached = self._data.get(key)
        return cached

    def store(self, scorer, smiles, raw):
        """Remember `raw` unless the scorer is cheap or `raw` is a failure."""
        if scorer.kind == CHEAP or scorer.is_failure(raw):
            return
        key = self._key(scorer, smiles)
        new = key not in self._data
        self._data[key] = raw
        if new and self.persist_dir:
            self._append(key, raw)

    def score(self, scorer, state, smiles=None):
        """Raw score of `state` through the cache."""
        if scorer.kind == CHEAP:
            return scorer.score(state)
        if smiles is None:
            smiles = state.to_smiles()
        cached = self.lookup(scorer, smiles)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        raw = scorer.score(state)
        self.store(scorer, smiles, raw)
        return raw

    def score_many(self, scorer, states):
        """Raw scores of `states` (same order) through the cache: the misses go to the scorer in ONE `score_many` call."""
        if scorer.kind == CHEAP:
            return scorer.score_many(states)
        smiles = [state.to_smiles() for state in states]
        raws = [self.lookup(scorer, s) for s in smiles]
        missing = {}                                  # first state of every SMILES that is not cached (duplicates scored once)
        for i, raw in enumerate(raws):
            if raw is None:
                missing.setdefault(smiles[i], i)
        self.hits += len(states) - len(missing)       # served without scoring (a repeat inside the batch counts too)
        self.misses += len(missing)
        if missing:
            fresh = dict(zip(missing, scorer.score_many([states[i] for i in missing.values()])))
            for s, raw in fresh.items():
                self.store(scorer, s, raw)
            raws = [fresh[smiles[i]] if raw is None else raw for i, raw in enumerate(raws)]
        return raws

    def __len__(self):
        return len(self._data)

    def stats(self):
        stats = {"hits": self.hits, "misses": self.misses, "size": len(self._data)}
        if self.persist_dir:
            stats["loaded"] = self.loaded
        return stats

    def clear(self):
        self._data.clear()
        self.hits = self.misses = 0
