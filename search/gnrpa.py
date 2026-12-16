"""Generalized Nested Rollout Policy Adaptation (GNRPA, Cazenave 2020) with a state-dependent policy of four small tables.

Level 0 is a playout; level l >= 1 repeats `gnrpa.iterations` times: run a level l-1 search with the current policy, keep the
best sequence seen at this level, adapt the policy towards it. The policy is  softmax(beta + shift):  beta is the generator's
own playout prior (heuristic_weight x log prior), shift the learned table entries of the move (search/policy.py). Nothing
about a move is learned per molecule: a move is known by (focus environment, signature), a few thousand keys in all (and slowly growing), so what
one molecule teaches applies to every later one.

Built like the NMCS engine: a `Search` with an explicit stack of frames (checkpointable), the scorer called through the
shared `ScoreCache` (`BATCH` scorers on a whole batch of molecules with one `score_many`, `WORKER` scorers inside pool tasks
next to the playout, `CHEAP` ones inline), `harvest` of the best distinct molecules, a timeout and a playout budget.
`gnrpa.batch` > 1 draws that many level-1 playouts with the same policy and scores them together (the policy is then slightly
stale inside a batch; 1 is the exact algorithm).
"""

import dataclasses
import logging
import random
import time
from typing import Any, Optional

from learning.store import ModelStore
from scoring.base import BATCH, WORKER
from search import pool
from search.base import Search, playout, register_search
from search.policy import Policy, adapt, encode_sequence, sample_playout

logger = logging.getLogger(__name__)


def _playout_task(task):
    """Pool worker: one playout with the policy, then the WORKER scorers (the expensive part, independent of the others)."""
    start, policy, cfg, heuristic_weight, seed, scorers = task
    steps, entropy = sample_playout(start, policy, cfg, heuristic_weight, random.Random(seed))
    return start, steps, entropy, {scorer.name: pool.worker_score(scorer, start) for scorer in scorers}


@dataclasses.dataclass
class Best:
    """The best sequence of a level: its utility, the recorded steps (for `adapt`) and the finished state."""
    utility: float
    steps: list
    state: Any


@dataclasses.dataclass
class Frame:
    level: int
    policy: Policy
    iteration: int = 0
    best: Optional[Best] = None
    phase: str = "loop"             # loop -> (waiting_child -> child_returned -> loop)*
    child_result: Optional[Best] = None


@register_search
class GNRPA(Search):

    algorithm = "gnrpa"
    _checkpoint_suffix = "gnrpa_checkpoint"
    _checkpoint_log_label = "GNRPA"

    def __init__(self, config, ctx, job_name, cache=None, scorers=None):
        super().__init__(config, ctx, job_name, cache, scorers)
        self.cfg = config.gnrpa
        self.level = config.level
        self.scorer = self._scorer(self.cfg.scorer)
        self.heuristic_weight = config.heuristic_weight
        self.harvest = config.harvest
        self.harvested = {}                  # SMILES -> utility of the best `harvest` distinct molecules seen
        self.harvested_moves = {}            # SMILES -> the moves that built it (encode_sequence), for the molecules above
        self.record_moves = config.policy.use
        self.policy_version, self.base_policy = None, Policy()
        if config.policy.use:                # the campaign's persistent policy: the search starts from its newest version
            store = ModelStore(config.run_path(config.paths.policy_dir))
            self.policy_version = store.latest()
            if self.policy_version is not None:
                self.base_policy = Policy(store.load(self.policy_version).w)       # a version stored with fewer tables is padded
        self.pool_size = config.pool_size()
        self.stats = {"playouts": 0, "adaptations": 0, "improvements": 0, "failures": 0, "entropy_sum": 0.0, "entropy_n": 0}
        self.start = None
        if self.scorer.kind == WORKER and self.pool_size <= 1:
            logger.info("gnrpa: %s is a worker-kind scorer and workers is 1: scoring runs in this process.", self.scorer.name)

    # ---------------------------------------------------------------- checkpoint
    def _search_payload(self):
        return {"harvested": self.harvested, "harvested_moves": self.harvested_moves, "stats": self.stats}

    def _restore_search(self, data):
        self.harvested = data.get("harvested", {})
        self.harvested_moves = data.get("harvested_moves", {})
        self.stats = data.get("stats", self.stats)

    def _checkpoint_log_lines(self, stack):
        top = stack[-1] if stack else None
        return [f"Playouts so far: {self.stats['playouts']}"] + ([f"Current GNRPA level: {top.level}, iteration {top.iteration}"] if top else [])

    # ------------------------------------------------------------------ results
    def harvest_list(self):
        """[(smiles, utility)] of the harvested molecules, best first."""
        return sorted(self.harvested.items(), key=lambda item: -item[1])

    def harvest_sequences(self):
        """{smiles: moves} of the harvested molecules (`search.policy.encode_sequence` form)."""
        return {smiles: self.harvested_moves[smiles] for smiles in self.harvested if smiles in self.harvested_moves}

    def summary(self):
        """Counters of the search: playouts, adaptations, improvements, failed scores, mean entropy of the drawn distributions."""
        s = self.stats
        return {**{k: s[k] for k in ("playouts", "adaptations", "improvements", "failures")}, "policy_version": self.policy_version,
                "mean_entropy": s["entropy_sum"] / s["entropy_n"] if s["entropy_n"] else 0.0}

    def _harvest(self, state, smiles, utility):
        if smiles in self.harvested:
            return
        self.harvested[smiles] = utility
        if self.record_moves:
            self.harvested_moves[smiles] = encode_sequence(state.seq)
        if len(self.harvested) > self.harvest:
            worst = min(self.harvested, key=self.harvested.get)
            del self.harvested[worst]
            self.harvested_moves.pop(worst, None)

    # ------------------------------------------------------------------ level 1: playouts
    def _play_batch(self, policy, n):
        """n playouts with `policy`, from the start state: [(state, steps, entropy)]. WORKER scorers run in the pool, next to the playout."""
        worker_scorers = [self.scorer] if self.scorer.kind == WORKER else []
        if self.pool_size > 1 and worker_scorers:
            tasks = [(self.start.clone(), policy, self.cfg, self.heuristic_weight, random.getrandbits(63), worker_scorers)
                     for _ in range(n)]
            out = []
            for state, steps, entropy, raws in pool.get_pool(self.pool_size, self.cache.persist_dir).map(_playout_task, tasks, chunksize=1):
                for name, (raw, seconds) in raws.items():
                    self._trace("timing", f"{name} {seconds}")
                    self._external[(name, state.to_smiles())] = raw
                out.append((state, steps, entropy))
            return out
        out = []
        for _ in range(n):
            state = self.start.clone()
            steps, entropy = sample_playout(state, policy, self.cfg, self.heuristic_weight, random)
            out.append((state, steps, entropy))
        return out

    def _prescore(self, states):
        """Score `states` with a BATCH scorer in one call; `_score` then finds the raw values."""
        if self.scorer.kind != BATCH:
            return
        todo = [s for s in states if (self.scorer.name, s.to_smiles()) not in self._external]
        if todo:
            start = time.perf_counter()
            for state, raw in zip(todo, self.cache.score_many(self.scorer, todo)):
                self._external[(self.scorer.name, state.to_smiles())] = raw
            self._trace("timing", f"{self.scorer.name}_batch{len(todo)} {time.perf_counter() - start}")

    def _run_batch(self, frame):
        n = min(self.cfg.batch, self.cfg.iterations - frame.iteration, self.cfg.max_playouts - self.stats["playouts"])
        played = self._play_batch(frame.policy, n)        # all with the policy as it is now
        self._prescore([state for state, _, _ in played])
        for state, steps, entropy in played:              # then absorbed one by one, each adapting the policy
            self.stats["playouts"] += 1
            self.stats["entropy_sum"] += entropy
            self.stats["entropy_n"] += 1
            self._offer(frame, self._evaluate(state, steps))
            frame.iteration += 1

    def _evaluate(self, state, steps):
        """Score a finished molecule: its Best (None when the score failed: a failure is never selected)."""
        scorer = self.scorer
        raw = self._score(scorer, state)
        smiles = state.to_smiles()
        self._trace("candidates", f"{smiles} {scorer.name} {raw}")
        if scorer.is_failure(raw):
            self.stats["failures"] += 1
            return None
        utility = scorer.utility(raw)
        if self.harvest:
            self._harvest(state, smiles, utility)
        return Best(utility, steps, state)

    # ------------------------------------------------------------------ one level's bookkeeping
    def _offer(self, frame, candidate):
        """A result of the level below (a playout at level 1): `>=` replaces the best (as NRPA does, so equal scores drift
        instead of freezing on the first), then the policy is adapted towards the best sequence of this level: after every
        iteration (`adapt: always`, the classic algorithm) or only when the best changed (`adapt: improvement`)."""
        improved = candidate is not None and (frame.best is None or candidate.utility >= frame.best.utility)
        if improved:
            frame.best = candidate
            self.stats["improvements"] += 1
            if frame.level == self.level:
                self._trace("progress", f"{self._elapsed()} {candidate.state.to_smiles()} {candidate.utility}")
        if frame.best is not None and (improved or self.cfg.adapt == "always"):
            frame.policy = adapt(frame.policy, frame.best.steps, self.cfg)     # a new policy: the parent's is untouched
            self.stats["adaptations"] += 1

    def _finish(self, stack):
        """Pop the top frame; its best goes to the parent. Returns (True, best) when the root frame finished."""
        frame = stack.pop()
        self._trace("frames", f"{self._elapsed()} {frame.level} {frame.best.utility if frame.best else None} "
                              f"policy {len(frame.policy)} max {frame.policy.largest():.2f}")
        if stack:
            stack[-1].child_result = frame.best
            stack[-1].phase = "child_returned"
            return False, None
        return True, frame.best

    def _spent(self):
        return self.stats["playouts"] >= self.cfg.max_playouts or self._timed_out()

    # ------------------------------------------------------------------ main loop
    def _search(self, start_state, stack):
        self.start = start_state.clone()
        if stack is None:
            stack = [Frame(self.level, self.base_policy)]
        best = self._loop(stack)
        if best is None:
            logger.warning("GNRPA: no molecule was scored successfully; returning a plain playout")
            return playout(self.start.clone(), self.heuristic_weight)
        return best.state

    def _loop(self, stack):
        while stack:
            self._checkpoint_if_needed(stack)         # a safe boundary
            frame = stack[-1]
            if frame.phase == "loop":
                if frame.iteration >= self.cfg.iterations or self._spent():
                    done, best = self._finish(stack)
                    if done:
                        return best
                elif frame.level == 1:
                    self._run_batch(frame)
                else:
                    frame.phase = "waiting_child"
                    stack.append(Frame(frame.level - 1, frame.policy))
            elif frame.phase == "child_returned":
                child, frame.child_result = frame.child_result, None
                self._offer(frame, child)
                frame.iteration += 1
                frame.phase = "loop"
            else:
                raise RuntimeError("Invalid GNRPA stack: a parent is waiting for a child that does not exist.")
        raise RuntimeError("GNRPA stack became empty unexpectedly.")
