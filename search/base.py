"""Shared machinery of the searches: the `Search` base class (checkpoint /
resume / run / scoring helpers), the algorithm registry and `playout()`.

A search is an explicit-stack state machine (no recursion), so it can be pickled
mid-search and resumed after a SLURM kill. One process-wide flag
(`search.checkpoint.request_checkpoint`, set by run_search's SIGUSR1
handler) asks the running search to checkpoint at its next frame boundary.
"""

import logging
import math
import random
import time

from game import smiles_gen
from scoring.base import BATCH, CHEAP
from scoring.cache import ScoreCache
from scoring.registry import make_scorer
from search.checkpoint import SearchCheckpointMixin
from settings.config import activate, active
from utils.result_writer import writeline
from utils.sampling import softmax_choice

logger = logging.getLogger(__name__)

SEARCHES = {}


def setup_process(config):
    """Install `config` in this process: make it the active configuration (paths, backend
    settings; settings.config.active) and configure the game (rules + n-gram table).
    Every entry point calls it once at start; every pool worker calls it with the parent's
    configuration (search.pool), so the workers play the same game."""
    activate(config)
    if config.generator == "graph":
        from graphgame import runtime
        runtime.configure(config)       # fitted model + prior, from graph.cache_dir or fitted once
    else:
        smiles_gen.configure(config)


def new_state():
    """The start state of the generator the active configuration names."""
    if active().generator == "graph":
        from graphgame.state import GraphState
        return GraphState.new()
    return smiles_gen.State.new()


def register_search(cls):
    """Class decorator: make `cls` selectable as `algorithm: <cls.algorithm>` in the config."""
    SEARCHES[cls.algorithm] = cls
    return cls


def make_search(config, ctx, job_name, cache=None):
    """Build the search `config.algorithm` names. `ctx` (a ScorerContext) carries
    the protein, Vina depth and O:C / N:C targets the scorers are built with;
    `cache` (a ScoreCache) may be shared by every molecule of a run."""
    from search import gnrpa, nmcs, nrpa, puct  # noqa: F401  (importing registers them)

    if config.algorithm == "sample":
        raise ValueError("algorithm: sample has no search; it only runs in a campaign (python -m main.run_campaign)")

    return SEARCHES[config.algorithm](config, ctx, job_name, cache)


def playout(state, heuristic_weight, rng=random):
    """Random (or n-gram-guided) rollout to a terminal state; plays `state` in place.

    Draws one number to pick a move uniformly and, when `heuristic_weight != 0`,
    a second one inside `softmax_choice` that replaces the pick (the first draw is
    then wasted, but dropping it would change every seeded run, so it stays)."""
    while not state.terminal():
        moves = state.legal_moves()
        if len(moves) == 0:
            return state
        i = int(len(moves) * rng.random())
        if heuristic_weight != 0.0:
            weights = [heuristic_weight * prior for prior in state.move_log_priors()]
            i = softmax_choice(weights, rng=rng)
        state.play(moves[i])
    return state


class Search(SearchCheckpointMixin):
    """Base of NMCS, NRPA and GNRPA.

    Subclasses set `algorithm`, build their scorers in `__init__` (after calling
    super), and implement `_search(start_state, stack)`, `_initial_stack(start_state)`
    and the checkpoint payload hooks. `run()` does the rest: resume from a
    checkpoint if one exists (refusing one made with a different configuration),
    search, and delete the checkpoint when the search completes.
    """

    algorithm = ""

    def __init__(self, config, ctx, job_name, cache=None, scorers=None):
        """`scorers` ({name: Scorer}) lets a pool worker reuse the exact scorer
        objects of the parent instead of rebuilding them from the registry."""
        self.config = config
        self.ctx = ctx
        self.job_name = job_name
        self.timeout = config.timeout
        self.cache = cache if cache is not None else ScoreCache()
        self.start_time = time.time()
        self._init_checkpoint_state()
        self._made = dict(scorers or {})
        # Raw scores computed elsewhere (pool workers), by (scorer name, SMILES):
        # unlike the cache this also holds failures, so a failed score is not
        # recomputed (slowly) in this process.
        self._external = {}

    # ---------------------------------------------------------------- scorers
    def _scorer(self, name):
        """One scorer object per name for this search."""
        if name not in self._made:
            self._made[name] = make_scorer(name, self.ctx)
        return self._made[name]

    def scorer_signature(self):
        return sorted((s.name, s.cache_key_params()) for s in self._made.values())

    def _score(self, scorer, state):
        """Raw score of `state`, through the cache (failures are never cached).
        Real scoring time is appended to `<job>_timing`."""
        if scorer.kind == CHEAP:
            return scorer.score(state)
        if self._external:
            external = self._external.get((scorer.name, state.to_smiles()))
            if external is not None:
                return external
        misses = self.cache.misses
        start = time.perf_counter()
        # a BATCH scorer is only ever called through score_many (a lone molecule is a batch of one)
        raw = self.cache.score_many(scorer, [state])[0] if scorer.kind == BATCH else self.cache.score(scorer, state)
        if self.cache.misses != misses:
            self._trace("timing", f"{scorer.name} {time.perf_counter() - start}")
        return raw

    # ------------------------------------------------------------------ trace
    def _elapsed(self):
        return time.time() - self.start_time

    def _timed_out(self):
        return self.timeout > 0.0 and self._elapsed() > self.timeout

    def _trace(self, kind, line):
        """Append a line to result/<job>_<kind>.csv (nothing when the job name is empty: the campaign's searches)."""
        if not self.job_name:
            return
        writeline(line + "\n", f"{self.job_name}_{kind}")

    # ------------------------------------------------------------- checkpoint
    def _checkpoint_payload(self):
        payload = {
            "fingerprint": self.fingerprint(),
            "scorer_signature": self.scorer_signature(),
        }
        payload.update(self._search_payload())
        return payload

    def _restore_payload(self, data):
        expected = {"fingerprint": self.fingerprint(), "scorer_signature": self.scorer_signature()}
        found = {k: data.get(k) for k in expected}
        if found != expected:
            diffs = []
            for key in expected:
                if found[key] != expected[key]:
                    diffs.append(f"{key}: checkpoint {found[key]!r} != current {expected[key]!r}")
            raise RuntimeError(
                f"Checkpoint {self.checkpoint_path} was made with a different configuration "
                "and cannot be resumed:\n" + "\n".join(diffs)
            )
        self._restore_search(data)

    def fingerprint(self):
        return self.config.fingerprint()

    def _search_payload(self):
        return {}

    def _restore_search(self, data):
        pass

    # -------------------------------------------------------------------- run
    def run(self, start_state):
        """Search from `start_state` (or from a checkpoint) and return the final State."""
        checkpoint = self.load_checkpoint()
        if checkpoint is not None:
            # After resuming, keep checkpoint refresh active.
            self.checkpoint_active = True
            self.last_checkpoint_time = time.time()
            stack = checkpoint["stack"]
        else:
            logger.info(f"No {self._checkpoint_log_label} checkpoint found. Starting fresh search.")
            stack = None
        state = self._search(start_state, stack)
        # Search completed: remove the mid-search checkpoint so the next molecule starts fresh.
        path = self.checkpoint_path
        if self._get_checkpoint().remove():
            logger.info(f"{self._checkpoint_log_label} search completed.\nRemoved checkpoint: {path}")
        return state

    def _search(self, start_state, stack):
        raise NotImplementedError
