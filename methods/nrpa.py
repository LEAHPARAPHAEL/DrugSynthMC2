"""Nested Rollout Policy Adaptation.

A 16-weight policy (one weight per `MoveType`) is adapted towards the best
sequence found at every nesting level. The objective is `config.scorer`
(default vina); Lipinskiness breaks ties. Always starts from `State.new()`. `--nrpa-batch B` (opt-in) runs the level-1 playouts B at a time in the worker pool.
"""

import logging
import math
import time

import numpy as np

from dsmc.constants import (
    DEFAULT_WORKERS,
    NRPA_ITERATIONS_PER_LEVEL,
    NRPA_MAX_MOLECULE_CALLS,
    NRPA_POLICY_LENGTH,
)
from dsmc.methods import pool
from dsmc.methods.base import Search, register_search
from dsmc.models.smiles_gen import State
from dsmc.scoring.lipinski import INVALID_LIPINSKI_SCORE

import random

logger = logging.getLogger(__name__)


def policy_playout(state, policy, rng=random):
    """Rollout where move m is drawn with probability proportional to
    exp(policy[m.move_type] + prior(m)); plays `state` in place."""
    while not state.terminal():
        moves = state.legal_moves()
        priors = state.move_log_priors()
        weight = 0
        for mv, prior in zip(moves, priors):
            weight = weight + math.exp(policy[mv.move_type] + prior)
        stop = rng.random() * weight
        move = 0
        weight = 0
        while True:
            weight = weight + math.exp(policy[moves[move].move_type] + priors[move])
            if weight >= stop:
                break
            move = move + 1
        state.play(moves[move])
    return state


def _playout_and_score(task):
    """Pool worker (--nrpa-batch): one policy rollout from the start state, then the scorers."""
    policy, seed, scorers = task
    state = policy_playout(State.new(), policy, random.Random(seed))
    return state, {scorer.name: pool.worker_score(scorer, state) for scorer in scorers}


@register_search
class NRPA(Search):

    algorithm = "nrpa"
    _checkpoint_suffix = "nrpa_checkpoint"
    _checkpoint_log_label = "NRPA"

    def __init__(self, config, ctx, job_name, cache=None):
        super().__init__(config, ctx, job_name, cache)
        self.scorer = self._scorer(config.scorer)
        self.lipinski = self._scorer("lipinski")
        self.num_mol_count = 0
        self.batch = config.nrpa_batch
        self.pool_size = config.workers if config.workers is not None else DEFAULT_WORKERS
        if self.batch > 1 and (self.pool_size <= 1 or self.scorer.cheap or not self.scorer.parallel_safe):
            logger.warning("--nrpa-batch > 1 needs a worker pool (--workers > 1) and an "
                           f"expensive parallel-safe scorer ({self.scorer.name} is not); running serially.")
            self.batch = 1
        self.max_mol_count = NRPA_MAX_MOLECULE_CALLS
        # "No molecule yet": the scorer's failure value (a failed score ties with it),
        # or -inf for a scorer that cannot fail.
        failure = self.scorer.failure_value
        self.seed_utility = -math.inf if failure is None else self.scorer.utility(failure)

    # ---------------------------------------------------------------- checkpoint
    def _search_payload(self):
        return {"num_mol_count": self.num_mol_count}

    def _restore_search(self, data):
        self.num_mol_count = data.get("num_mol_count", 0)

    def _checkpoint_log_lines(self, stack):
        return [f"Calls so far: {self.num_mol_count}"]

    # ------------------------------------------------------------------ policy
    def playout(self, state, policy):
        return policy_playout(state, policy)

    def adapt(self, sequence, policy):
        """
        Policy is adapted on the best current seq found (initiating a new State to trace the best sequence)
        by increasing the weight of the best actions
        then descreasing the weights of all the moves proportionally to their probabilities of being played
        """
        alpha = 1
        polp = np.array(policy)
        state = State.new()
        while not state.terminal():
            moves = state.legal_moves()
            priors = state.move_log_priors()
            z = 0
            for mv, prior in zip(moves, priors):
                z = z + math.exp(policy[mv.move_type] + prior)
            move = sequence[len(state.seq)]  # move is the legal move chosen
            polp[move.move_type] += alpha
            for mv, prior in zip(moves, priors):
                proba = math.exp(policy[mv.move_type] + prior) / z
                polp[mv.move_type] -= alpha * proba
            state.play(move)
        return polp

    # ------------------------------------------------------------------ frames
    def _make_frame(self, level, policy, bound_lip, bound_utility):
        return {
            "level": level,
            "policy": policy,
            "bound_lip": bound_lip,
            "bound_utility": bound_utility,
            "best_state": None,
            # Seeded from the inherited bound rather than a blank value, so
            # "is this better" is judged against the whole tree so far.
            "best_lip": bound_lip,
            "best_utility": bound_utility,
            "iteration": 0,
            # phases: init -> loop_start -> waiting_child -> child_returned -> loop_start ...
            "phase": "init",
            "child_result": None,
        }

    def _finish(self, stack, result_state):
        stack.pop()
        if stack:
            parent = stack[-1]
            parent["child_result"] = result_state
            parent["phase"] = "child_returned"
            return None
        return result_state

    def _absorb(self, frame, state):
        lip = self.lipinski.score(state)
        raw = self._score(self.scorer, state)
        utility = self.scorer.utility(raw)
        smiles = state.to_smiles()
        self._trace("candidates", f"{smiles} {self.scorer.name} {raw}")
        better = utility > frame["best_utility"] or (
            utility == frame["best_utility"] and lip > frame["best_lip"]
        )
        if not better:
            return
        frame["best_lip"] = lip
        frame["best_utility"] = utility
        frame["best_state"] = state
        if not self.scorer.is_failure(raw) and lip != INVALID_LIPINSKI_SCORE:
            self._trace("progress", f"{self._elapsed()} {smiles} {lip} {raw}")
        # The policy moves towards the new best; the adapted policy is also used
        # for this frame's remaining iterations and any further-recursed children.
        frame["policy"] = self.adapt(state.seq, frame["policy"])
        self._trace("policy", str(frame["policy"]))

    def _run_batch(self, frame):
        """--nrpa-batch: n playouts of this level-1 frame run in the worker pool, all with the
        policy as it is now; then they are absorbed one by one in order (each improvement still
        adapts the policy, so only the later playouts of the batch are 'stale')."""
        n = min(self.batch, NRPA_ITERATIONS_PER_LEVEL - frame["iteration"],
                self.max_mol_count - 1 - self.num_mol_count)
        policy = list(frame["policy"])
        scorers = [self.scorer] if not self.scorer.cheap else []
        tasks = [(policy, random.getrandbits(63), scorers) for _ in range(n)]
        pool_ = pool.get_pool(self.pool_size, self.cache.persist_dir)
        for state, raws in pool_.map(_playout_and_score, tasks, chunksize=1):
            smiles = state.to_smiles()
            for name, (raw, seconds) in raws.items():
                self._trace("timing", f"{name} {seconds}")
                self._external[(name, smiles)] = raw
            self.num_mol_count += 1
            self._absorb(frame, state)
            frame["iteration"] += 1

    def _use_batch(self, frame):
        return (self.batch > 1 and frame["level"] == 1
                and self.max_mol_count - 1 - self.num_mol_count >= 1)

    # -------------------------------------------------------------- main loop
    def _search(self, start_state, stack):
        if stack is None:
            policy = [0.0] * NRPA_POLICY_LENGTH  # one weight per move code
            stack = [self._make_frame(self.config.level, policy, INVALID_LIPINSKI_SCORE, self.seed_utility)]
        while stack:
            self._checkpoint_if_needed(stack)  # safe checkpoint boundary
            frame = stack[-1]
            phase = frame["phase"]
            if phase == "init":
                self.num_mol_count += 1
                if self.num_mol_count >= self.max_mol_count:
                    logger.warning(f"NRPA call limit ({self.max_mol_count}) reached")
                    result = self._finish(stack, self.playout(State.new(), frame["policy"]))
                elif frame["level"] == 0:
                    result = self._finish(stack, self.playout(State.new(), frame["policy"]))
                else:
                    frame["best_state"] = State.new()
                    frame["phase"] = "loop_start"
                    continue
            elif phase == "loop_start":
                if frame["iteration"] >= NRPA_ITERATIONS_PER_LEVEL or self._timed_out():
                    result = self._finish(stack, frame["best_state"])
                elif self._use_batch(frame):
                    self._run_batch(frame)
                    continue
                else:
                    child_lip = max(frame["bound_lip"], frame["best_lip"])
                    child_utility = max(frame["bound_utility"], frame["best_utility"])
                    frame["phase"] = "waiting_child"
                    stack.append(self._make_frame(frame["level"] - 1, frame["policy"], child_lip, child_utility))
                    continue
            elif phase == "waiting_child":
                raise RuntimeError("Invalid NRPA stack: parent is waiting for a child that does not exist.")
            elif phase == "child_returned":
                state, frame["child_result"] = frame["child_result"], None
                self._absorb(frame, state)
                frame["iteration"] += 1
                frame["phase"] = "loop_start"
                continue
            else:
                raise RuntimeError(f"Unknown NRPA frame phase: {phase}")
            if result is not None:
                return result
        raise RuntimeError("NRPA stack became empty unexpectedly.")
