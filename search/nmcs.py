"""Nested Monte Carlo Search with one scorer per level.

One engine covers what used to be two (revNMCS and lazy NMCS):

* `config.level_scorers` gives the scorer of every level: a frame at level l ranks
  its candidates with `scorers[l - 1]`. Level 1 candidates are random playouts.
* `config.prune_ratio` (None = off) switches on lazy pruning: before descending into
  a level>=2 candidate its value is estimated (playouts, or the scorer applied to
  the unfinished molecule) and candidates estimated below
  `mean + (max - mean) * prune_ratio` get a single playout instead of a sub-search.
* `config.width` samples that many candidates per node (0 = every legal move).
* `config.tie_break` ("lipinski") orders candidates with equal scores.
* `config.result`: "frame-best" returns what the top-level frame ended with;
  "best-terminal" returns the best molecule seen anywhere, ranked by the top-level
  scorer and, on a tie, by `best_secondary_scorer`.

Explicit stack of `Frame`s (no recursion) so a search can be checkpointed and resumed.
"""

import dataclasses
import logging
import math
import random
import time
from typing import Any, List, Optional

from scoring.base import BATCH, CHEAP, WORKER
from search import pool
from search.base import Search, playout, register_search

logger = logging.getLogger(__name__)

# ------------------------------------------------------- worker tasks (pool)


def _playout_and_score(task):
    """Runs in a pool worker: one random playout from `state`, then the given
    scorers. These are the expensive, mutually independent parts of evaluating a
    candidate; everything else stays in the main process.

    `seed` seeds a private random.Random for this task, so sibling tasks do not
    share RNG state across processes; the caller draws it from the main
    process's own random state (in move order), so that state still advances
    deterministically and a checkpoint saved right after the batch never replays
    randomness already spent on it.
    """
    state, heuristic_weight, seed, scorers = task
    playout(state, heuristic_weight, rng=random.Random(seed))
    return state, {scorer.name: pool.worker_score(scorer, state) for scorer in scorers}


def _run_subsearch(task):
    """Runs in a pool worker (parallel_level): the whole sub-search of one
    candidate, serially, with a private random seed. Returns what the parent
    needs to carry on as if the child frame had returned: the result state, the
    best terminal and harvested molecules found, the pruning observations (replayed in the parent) and the
    raw scores of the result state under the parent's scorers."""
    config, ctx, job_name, scorers, start_time, state, level, seed, prune_state, score_names = task
    random.seed(seed)
    search = NMCS(config, ctx, job_name, cache=pool.worker_cache(), scorers=scorers)
    search.start_time = start_time
    search.pool_size = 1                    # workers are daemonic: no nested pools
    search.parallel_level = 0
    search.checkpoint_active = False
    if prune_state is not None:
        search.pruner = prune_state
        search.pruner.record = True
        search.pruner.observed = []
        pruned0, spared0 = search.pruner.pruned, search.pruner.spared
    result = search._loop([search._new_frame(state, level)])
    raws = {}
    for name in score_names:
        scorer = search._scorer(name)
        raws[(name, result.to_smiles())] = search._score(scorer, result)
    observed = search.pruner.observed if search.pruner is not None else []
    deltas = (search.pruner.pruned - pruned0, search.pruner.spared - spared0) if search.pruner is not None else (0, 0)
    return result, search.best_terminal, observed, deltas, raws, search.harvested


# ------------------------------------------------------------------- bookkeeping

@dataclasses.dataclass
class Candidate:
    """One move tried at a node: the state after the move (a finished molecule
    at level 1) and its pruning estimate."""
    state: Any
    estimate: float = 0.0


@dataclasses.dataclass
class Frame:
    state: Any                       # the node; advances as the best sequence is played
    level: int
    best_state: Any                  # best finished/extended state found at this node
    best_utility: Optional[float] = None
    best_lipinski: Optional[float] = None
    moves: Optional[list] = None     # legal moves of `state`
    order: Optional[list] = None     # width_sampling "prior": indices into `moves` of the candidates, in the order tried
    gen_index: int = 0
    candidates: List[Candidate] = dataclasses.field(default_factory=list)
    cand_index: int = 0
    # phases: while_start -> gen -> process -> (waiting_child -> child_returned -> process)* -> after_for
    phase: str = "while_start"
    child_result: Any = None


class Pruner:
    """Running mean / max of candidate estimates per (scorer, sequence length):
    the threshold below which a level>=2 candidate is not searched deeper."""

    def __init__(self, ratio, window):
        self.ratio = ratio
        self.window = window          # 0 = cumulative mean, else sliding of that width
        self.mean = {}                # key -> [value, n]
        self.max = {}
        self.pruned = 0
        self.spared = 0
        self.record = False           # worker sub-searches log their observations for the parent
        self.observed = []

    def observe(self, key, value):
        if self.record:
            self.observed.append((key, value))
        if key not in self.max or self.max[key] < value:
            self.max[key] = value
        entry = self.mean.setdefault(key, [0.0, 0.0])
        val, n = entry
        if self.window == 0:
            entry[0] = (val * n + value) / (n + 1.0)
        else:
            s = float(self.window)
            if s > n:
                s = n
            entry[0] = val * s / (s + 1.0) + value / (s + 1.0)
        entry[1] = n + 1.0

    def threshold(self, key):
        mean = self.mean[key][0]
        return mean + (self.max[key] - mean) * self.ratio

    def should_prune(self, key, estimate):
        if estimate < self.threshold(key):
            self.pruned += 1
            return True
        self.spared += 1
        return False


# ------------------------------------------------------------------------ search

@register_search
class NMCS(Search):

    algorithm = "nmcs"
    _checkpoint_suffix = "nmcs_checkpoint"
    _checkpoint_log_label = "NMCS"

    def __init__(self, config, ctx, job_name, cache=None, scorers=None):
        super().__init__(config, ctx, job_name, cache, scorers)
        names = config.resolved_level_scorers()
        self.level = config.level
        self.scorers = [self._scorer(n) for n in names]       # index 0 = level 1
        self.top_scorer = self.scorers[-1]
        self.tie_scorer = self._scorer("lipinski") if config.tie_break == "lipinski" else None
        self.track_best = config.result == "best-terminal"
        self.secondary = self._scorer(config.secondary_scorer_name()) if self.track_best else None
        self.harvest = config.harvest
        self.harvested = {}                 # SMILES -> top-scorer utility of the best `harvest` distinct terminal molecules seen
        self.batch_size = config.batch_size
        # Scorers that rank every finished molecule besides the frame's own (result: best-terminal, harvest).
        self._terminal_scorers = [self.top_scorer, self.secondary] if self.track_best else [self.top_scorer] if self.harvest else []
        self.heuristic_weight = config.heuristic_weight
        self.width = config.width
        self.width_sampling = config.width_sampling
        self.pruner = Pruner(config.prune_ratio, config.prune_window) if config.pruning else None
        self.prune_playouts = config.prune_playouts
        self.pool_size = config.pool_size()
        self.pool_estimates = config.pool_estimates
        self.parallel_level = config.parallel_level
        if (self.pool_estimates or self.parallel_level) and self.pool_size <= 1:
            logger.warning("pool_estimates / parallel_level need a worker pool "
                           "(workers > 1); running serially.")
        # Best terminal molecule of this search, as (state, top utility, secondary utility).
        self.best_terminal = None
        if self.track_best and self.top_scorer.kind != CHEAP:
            logger.warning(
                "result: best-terminal ranks every finished molecule with the top-level "
                f"scorer ({self.top_scorer.name}), which is expensive; result: frame-best avoids it."
            )
        self._scorer_cache = {}

    def _scorers_of(self, level, kind):
        """Scorers of `kind` that rank a finished molecule of a frame at `level`: the frame's own, plus the
        best-terminal / harvest ones. WORKER scorers are computed in the pool next to the playout, BATCH ones
        in the parent, on a whole batch."""
        if (level, kind) not in self._scorer_cache:
            unique = {s.name: s for s in [self.scorers[level - 1], *self._terminal_scorers]}
            self._scorer_cache[(level, kind)] = [s for s in unique.values() if s.kind == kind]
        return self._scorer_cache[(level, kind)]

    def _pool_scorers(self, level):
        return self._scorers_of(level, WORKER)

    def _pool(self):
        return pool.get_pool(self.pool_size, self.cache.persist_dir)

    # ---------------------------------------------------------------- checkpoint
    def _search_payload(self):
        return {"best_terminal": self.best_terminal, "pruner": self.pruner, "harvested": self.harvested}

    def _restore_search(self, data):
        self.best_terminal = data.get("best_terminal")
        self.pruner = data.get("pruner")
        self.harvested = data.get("harvested", {})

    def _checkpoint_log_lines(self, stack):
        lines = []
        if stack:
            top = stack[-1]
            lines.append(f"Current NMCS level: {top.level}")
            lines.append(f"Current state: {top.state.to_smiles()}")
        if self.pruner is not None:
            lines.append(f"Pruned: {self.pruner.pruned}  Spared: {self.pruner.spared}")
        return lines

    # ------------------------------------------------------------------ helpers
    def _new_frame(self, state, level):
        return Frame(state=state, level=level, best_state=state.clone())

    def _smiles(self, state):
        return state.to_smiles()

    def _consider(self, frame, state):
        """Score a finished candidate with the frame's scorer, offer it to the frame
        (and to the best-terminal tracker). Returns its utility (failures included,
        so estimates see them, but a failed score is never selected)."""
        scorer = self.scorers[frame.level - 1]
        raw = self._score(scorer, state)
        utility = scorer.utility(raw)
        self._trace("candidates", f"{self._smiles(state)} {frame.level} {scorer.name} {raw}")
        if self._terminal_scorers:
            self._track_terminal(state)
        if scorer.is_failure(raw):
            return utility
        better = frame.best_utility is None or utility > frame.best_utility
        lip = None
        if self.tie_scorer is not None:
            lip = self.tie_scorer.score(state)
            if not better and utility == frame.best_utility:
                better = lip > frame.best_lipinski
        if better:
            frame.best_state = state
            frame.best_utility = utility
            frame.best_lipinski = lip
            if frame.level == self.level:
                self._trace("progress", f"{self._elapsed()} {self._smiles(state)} {utility}")
        return utility

    def _harvest(self, state):
        """Keep the `harvest` best distinct terminal molecules by top-scorer utility."""
        raw = self._score(self.top_scorer, state)
        smiles = self._smiles(state)
        if self.top_scorer.is_failure(raw) or smiles in self.harvested:
            return
        self.harvested[smiles] = self.top_scorer.utility(raw)
        if len(self.harvested) > self.harvest:
            del self.harvested[min(self.harvested, key=self.harvested.get)]

    def _merge_harvest(self, other):
        """Adopt the molecules a worker sub-search harvested."""
        for smiles, utility in other.items():
            if smiles not in self.harvested:
                self.harvested[smiles] = utility
        while len(self.harvested) > self.harvest:
            del self.harvested[min(self.harvested, key=self.harvested.get)]

    def harvest_list(self):
        """[(smiles, utility)] of the harvested molecules, best first."""
        return sorted(self.harvested.items(), key=lambda item: -item[1])

    def _track_terminal(self, state):
        """Terminal-molecule bookkeeping: the harvest list, and for result: best-terminal the top-level scorer
        first, the secondary scorer on ties."""
        if not state.terminal():
            return
        if self.harvest:
            self._harvest(state)
        if not self.track_best:
            return
        secondary_raw = self._score(self.secondary, state)
        if not isinstance(secondary_raw, (int, float)) or not math.isfinite(secondary_raw):
            return
        top_utility = self.top_scorer.utility(self._score(self.top_scorer, state))
        secondary_utility = self.secondary.utility(secondary_raw)
        if self._terminal_is_better(top_utility, secondary_utility):
            self.best_terminal = (state.clone(), top_utility, secondary_utility)
            logger.info(
                f"New best terminal candidate: {self._smiles(state)} "
                f"{self.top_scorer.name}={top_utility} {self.secondary.name}={secondary_utility}"
            )

    def _terminal_is_better(self, top_utility, secondary_utility):
        best = self.best_terminal
        return (
            best is None
            or top_utility > best[1]
            or (math.isclose(top_utility, best[1], rel_tol=1e-12, abs_tol=1e-12) and secondary_utility > best[2])
        )

    def _merge_terminal(self, candidate):
        """Adopt a best terminal found by a worker sub-search if it beats ours."""
        if candidate is not None and self._terminal_is_better(candidate[1], candidate[2]):
            self.best_terminal = candidate

    def _finish(self, stack, result_state):
        """Pop the top frame. Returns the final State when the root frame finishes."""
        frame = stack.pop()
        if frame.best_utility is not None:
            scorer = self.scorers[frame.level - 1]
            self._trace("frames", f"{self._elapsed()} {self._smiles(frame.best_state)} {frame.level} "
                                  f"{scorer.name} {frame.best_utility}")
        if stack:
            parent = stack[-1]
            parent.child_result = result_state
            parent.phase = "child_returned"
            return None
        return result_state

    # ------------------------------------------------------------ gen: candidates
    def _prior_order(self, frame):
        """`width_sampling: prior`: up to `width` distinct moves, drawn with probability proportional to
        exp(heuristic_weight x log prior) (Gumbel top-k); a node with at most `width` moves tries all of them."""
        n = len(frame.moves)
        if n <= self.width:
            return list(range(n))
        priors = frame.state.move_log_priors()
        keys = [self.heuristic_weight * p - math.log(-math.log(min(max(random.random(), 1e-12), 1.0 - 1e-12)))
                for p in priors]
        return sorted(range(n), key=keys.__getitem__, reverse=True)[:self.width]

    def _pick_move(self, frame):
        moves = frame.moves
        if frame.order is not None:
            return moves[frame.order[frame.gen_index]]
        if self.width > 0:
            return moves[int(len(moves) * random.random())]
        return moves[frame.gen_index]

    def _gen_in_pool(self, frame):
        """Do this node's playouts (and WORKER scorings) in the pool? Level 1: when a WORKER scorer needs them.
        Level >= 2: only the opt-in `pool_estimates`."""
        if self.pool_size <= 1:
            return False
        if frame.level <= 1:
            return bool(self._pool_scorers(1))
        return (self.pool_estimates and self.pruner is not None and self.prune_playouts > 0
                and bool(self._pool_scorers(frame.level)))

    def _gen_chunk(self, frame):
        """Build the next candidates of `frame`, until about `batch_size` molecules are ready to be scored, then
        score them in one go. Level 1: each candidate is played out to a molecule. Level >= 2 with pruning: each
        candidate gets `prune_playouts` estimate playouts (or the scorer's value of the unfinished molecule when
        that is 0); the playouts are also offered to the frame as molecules. Random draws come in candidate
        order, so the serial path is the same stream as one-candidate-at-a-time."""
        level1 = frame.level <= 1
        estimating = not level1 and self.pruner is not None
        per_candidate = 1 if level1 else self.prune_playouts if estimating else 0
        in_pool = self._gen_in_pool(frame)
        starts, rolled, tasks, size = [], [], [], 0
        while frame.gen_index < self._width_of(frame) and (not starts or size < self.batch_size):
            state = frame.state.clone()
            state.play(self._pick_move(frame))
            starts.append(state)
            for _ in range(per_candidate):
                start = state if level1 else state.clone()
                if in_pool:
                    # seed drawn here, in order, so this process's random state advances as if the playout ran here
                    tasks.append((start, self.heuristic_weight, random.getrandbits(63), self._pool_scorers(frame.level)))
                else:
                    rolled.append(playout(start, self.heuristic_weight))
            size += max(per_candidate, 1)
            frame.gen_index += 1
        if in_pool:
            for state, raws in self._pool().map(_playout_and_score, tasks, chunksize=None if level1 else 1):
                self._absorb_raws(state, raws)
                rolled.append(state)
        if level1:
            self._prescore(rolled, 1)
            frame.candidates += [Candidate(state) for state in rolled]
        elif estimating:
            self._prescore(rolled or starts, frame.level)
            self._add_estimated(frame, starts, rolled, per_candidate)
        else:
            frame.candidates += [Candidate(state) for state in starts]

    def _add_estimated(self, frame, starts, rollouts, per_candidate):
        """Candidates with their pruning estimate: the mean utility of their playouts, in candidate order."""
        scorer = self.scorers[frame.level - 1]
        done = iter(rollouts)
        for start in starts:
            if per_candidate:
                total = 0.0
                for _ in range(per_candidate):
                    total += self._consider(frame, next(done))
                estimate = total / per_candidate
            else:
                estimate = scorer.utility(self._score(scorer, start))
            self.pruner.observe((scorer.name, len(frame.state.seq)), estimate)
            frame.candidates.append(Candidate(start, estimate))

    def _prescore(self, states, level):
        """Score `states` with the BATCH scorers a frame at `level` needs, in one call each; `_score` then finds them."""
        for scorer in self._scorers_of(level, BATCH):
            todo = [state for state in states if (scorer.name, self._smiles(state)) not in self._external]
            if not todo:
                continue
            start = time.perf_counter()
            for state, raw in zip(todo, self.cache.score_many(scorer, todo)):
                self._external[(scorer.name, self._smiles(state))] = raw
            self._trace("timing", f"{scorer.name}_batch{len(todo)} {time.perf_counter() - start}")

    def _absorb_raws(self, state, raws):
        smiles = self._smiles(state)
        for name, (raw, seconds) in raws.items():
            self._trace("timing", f"{name} {seconds}")
            self._external[(name, smiles)] = raw

    def _process_parallel(self, frame):
        """parallel_level: every candidate of this level K+1 node that is not pruned
        gets its level-K sub-search run to the end in a pool worker; the results are
        then taken in candidate order, exactly as child frames returning one by one.
        Pruning decisions are made up front, from the statistics of the generation
        phase; the workers' own observations are replayed here afterwards."""
        scorer = self.scorers[frame.level - 1]
        key = (scorer.name, len(frame.state.seq))
        prune = [self.pruner is not None and self.pruner.should_prune(key, c.estimate)
                 for c in frame.candidates]
        score_names = [s.name for s in self._pool_scorers(frame.level)]
        tasks = [
            (self.config, self.ctx, self.job_name, self._made, self.start_time, c.state,
             frame.level - 1, random.getrandbits(63), self.pruner, score_names)
            for c, pruned in zip(frame.candidates, prune) if not pruned
        ]
        outcomes = iter(self._pool().map(_run_subsearch, tasks, chunksize=1))
        for candidate, pruned in zip(frame.candidates, prune):
            if pruned:
                state = playout(candidate.state, self.heuristic_weight)
            else:
                state, best_terminal, observed, (n_pruned, n_spared), raws, harvested = next(outcomes)
                self._external.update(raws)
                self._merge_terminal(best_terminal)
                self._merge_harvest(harvested)
                for obs_key, value in observed:
                    self.pruner.observe(obs_key, value)
                if self.pruner is not None:
                    self.pruner.pruned += n_pruned
                    self.pruner.spared += n_spared
            self._consider(frame, state)
        frame.cand_index = len(frame.candidates)

    def _width_of(self, frame):
        if frame.order is not None:
            return len(frame.order)
        return self.width if self.width > 0 else len(frame.moves)

    def _use_parallel_children(self, frame):
        return (self.parallel_level > 0 and self.pool_size > 1
                and frame.level == self.parallel_level + 1 and frame.cand_index == 0)

    # ------------------------------------------------------------------ main loop
    def _search(self, start_state, stack):
        if stack is None:
            stack = [self._new_frame(start_state.clone(), self.level)]
        result = self._loop(stack)
        if self.track_best and self.best_terminal is not None:
            return self.best_terminal[0].clone()
        return result

    def _loop(self, stack):
        """Run the frames on `stack` until the bottom one finishes; returns its result."""
        while stack:
            self._checkpoint_if_needed(stack)  # safe checkpoint boundary
            frame = stack[-1]
            phase = frame.phase
            if phase == "while_start":
                if frame.state.terminal():
                    result = self._finish(stack, frame.state)
                elif self._timed_out():
                    result = self._finish(stack, frame.best_state)
                else:
                    frame.moves = frame.state.legal_moves()
                    frame.order = self._prior_order(frame) if self.width_sampling == "prior" else None
                    frame.gen_index = 0
                    frame.candidates = []
                    frame.phase = "gen"
                    continue
            elif phase == "gen":
                if frame.gen_index >= self._width_of(frame):
                    frame.cand_index = 0
                    frame.phase = "process"
                    continue
                if self._timed_out():
                    result = self._finish(stack, frame.best_state)
                else:
                    self._gen_chunk(frame)
                    continue
            elif phase == "process":
                if frame.cand_index >= len(frame.candidates):
                    frame.phase = "after_for"
                    continue
                if self._timed_out():
                    result = self._finish(stack, frame.best_state)
                elif self._use_parallel_children(frame):
                    self._process_parallel(frame)
                    continue
                else:
                    self._process_candidate(stack, frame)
                    continue
            elif phase == "waiting_child":
                # The child frame is on top while the parent waits; reaching a
                # waiting frame means the stack is corrupt.
                raise RuntimeError("Invalid NMCS stack: parent is waiting for a child that does not exist.")
            elif phase == "child_returned":
                state, frame.child_result = frame.child_result, None
                self._consider(frame, state)
                frame.cand_index += 1
                frame.phase = "process"
                continue
            elif phase == "after_for":
                if len(frame.best_state.seq) == len(frame.state.seq):
                    # No candidate beat the node itself: nothing more to play here.
                    result = self._finish(stack, frame.best_state)
                else:
                    frame.state.play(frame.best_state.seq[len(frame.state.seq)])
                    self._trace(
                        "steps",
                        f"{self._elapsed()} {self._smiles(frame.state)} {frame.level} {frame.best_utility}",
                    )
                    frame.phase = "while_start"
                    continue
            else:
                raise RuntimeError(f"Unknown NMCS frame phase: {phase}")
            if result is not None:
                return result
        raise RuntimeError("NMCS stack became empty unexpectedly.")

    def _process_candidate(self, stack, frame):
        candidate = frame.candidates[frame.cand_index]
        state = candidate.state
        if frame.level > 1:
            if self.pruner is None or not self.pruner.should_prune(
                (self.scorers[frame.level - 1].name, len(frame.state.seq)), candidate.estimate
            ):
                frame.phase = "waiting_child"
                stack.append(self._new_frame(state, frame.level - 1))
                return
            state = playout(state, self.heuristic_weight)
        self._consider(frame, state)
        frame.cand_index += 1
