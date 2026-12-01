from dsmc.models.smiles_gen import State
from dsmc.tools.result_writer import writeline
from dsmc.tools.checkpoint_utils import SearchCheckpointMixin
from dsmc.constants import (
    CHECKPOINT_INTERVAL,
    NRPA_ITERATIONS_PER_LEVEL,
    NRPA_MAX_MOLECULE_CALLS,
    NRPA_POLICY_LENGTH,
)

import copy
import logging
import math
import random
import time
import numpy as np


logger = logging.getLogger(__name__)

_checkpoint_requested = False


def request_checkpoint():
    global _checkpoint_requested
    _checkpoint_requested = True


class NRPA(SearchCheckpointMixin):

    _checkpoint_suffix = "nrpa_checkpoint"
    _checkpoint_log_label = "NRPA"

    def __init__(self):

        self.timeout = -1.0
        self.registerName = ""
        self.start_time = time.time()
        self.num_mol_count = 0
        self.max_nrpa_mol_count = NRPA_MAX_MOLECULE_CALLS
        self._init_checkpoint_state()


    def playout(self, st: State, policy):

        while not st.terminal():
            moves = st.legal_moves()
            weight = 0
            for mv in moves:
                weight = weight + math.exp(policy[st.code(mv)] + st.heuristic(mv))
            stop = random.random() * weight
            move = 0
            weight = 0
            while True:
                weight = weight + math.exp(
                    policy[st.code(moves[move])] + st.heuristic(moves[move])
                )
                if weight >= stop:
                    break
                move = move + 1
            st.play(moves[move])
        return st


    def adapt(self, sequence, policy):
        """
        Policy is adapted on the best current seq found (initiating a new State to trace the best sequence)
        by increasing the weight of the best actions
        then descreasing the weights of all the moves proportionally to their probabilities of being played
        """
        alpha = 1
        polp = np.array(policy)
        st = State.new()
        while not st.terminal():
            moves = st.legal_moves()
            z = 0
            for mv in moves:
                z = z + math.exp(policy[st.code(mv)] + st.heuristic(mv))
            move = sequence[len(st.seq)]  # move is the legal move chosen
            polp[st.code(move)] += alpha
            for i in range(len(moves)):
                proba = math.exp(policy[st.code(moves[i])] + st.heuristic(moves[i])) / z
                pAdjusted = alpha * proba
                polp[st.code(moves[i])] -= pAdjusted
            st.play(move)
        return polp


    def _make_frame(self, level, policy, alpha_lip, beta_kd):

        return {
            "level": level,
            "policy": policy,
            "alpha_lip": alpha_lip,
            "beta_kd": beta_kd,
            "local_best_state": None,
            # Seeded from the inherited bound rather than a blank -2/1000,
            # so "is this better" is judged against the whole tree so far.
            "local_best_state_lip": alpha_lip,
            "local_best_state_kd": beta_kd,
            "iteration": 0,
            # possible phases:
            # init
            # loop_start
            # waiting_child
            # child_returned
            "phase": "init",
            "child_result": None,
        }


    def _checkpoint_extra_fields(self, stack, protein, init_level):
        return {
            "protein": protein,
            "init_level": init_level,
            "timeout": self.timeout,
            "num_mol_count": self.num_mol_count,
            "max_nrpa_mol_count": self.max_nrpa_mol_count,
        }

    def _checkpoint_extra_log_lines(self, stack):
        return [f"Calls so far: {self.num_mol_count}"]

    def _restore_extra_fields(self, data):
        self.num_mol_count = data.get("num_mol_count", 0)
        self.max_nrpa_mol_count = data.get("max_nrpa_mol_count", self.max_nrpa_mol_count)

    def _checkpoint_if_needed(self, stack, protein, init_level):

        global _checkpoint_requested
        now = time.time()
        # USR1 has requested the first checkpoint.
        if _checkpoint_requested:
            logger.info(
                "NRPA checkpoint request received\n"
                "Saving active recursive search..."
            )
            self.checkpoint_active = True
            self.save_checkpoint(stack, protein, init_level)
            _checkpoint_requested = False
            return
        # Once USR1 has activated checkpointing,
        # keep refreshing until walltime.
        if self.checkpoint_active:
            if (
                now - self.last_checkpoint_time
                >= CHECKPOINT_INTERVAL
            ):
                self.save_checkpoint(stack, protein, init_level)


    def _finish_frame(self, stack, result_state):

        stack.pop()
        # Return to parent frame.
        if len(stack) > 0:
            parent = stack[-1]
            parent["child_result"] = result_state
            parent["phase"] = "child_returned"
            return None
        # Top-level search finished.
        return result_state


    def _absorb_result(self, frame, new_state, protein):

        new_state_lip = new_state.lipinskiness()
        new_state_kd = new_state.kd_score(protein)
        writeline(
            str(new_state.smile_to_smile(new_state.SMILE)) + " " + str(new_state_kd) + "\n",
            f"{self.registerName}_dock"
        )
        better = (
            new_state_kd < frame["local_best_state_kd"]
            or (
                new_state_kd == frame["local_best_state_kd"]
                and new_state_lip > frame["local_best_state_lip"]
            )
        )
        if not better:
            return
        frame["local_best_state_lip"] = new_state_lip
        frame["local_best_state_kd"] = new_state_kd
        frame["local_best_state"] = new_state
        if frame["local_best_state_kd"] != 1000 and frame["local_best_state_lip"] != -2:
            smile = new_state.smile_to_smile(new_state.SMILE)
            writeline(
                str(time.time() - self.start_time) + " " + smile + " "
                + str(frame["local_best_state_lip"]) + " "
                + str(frame["local_best_state_kd"]) + "\n",
                f"{self.registerName}"
            )
        # Now that bestState has been updated, also update the policy.
        # This updated policy is also used for this frame's remaining
        # iterations and any further-recursed children.
        frame["policy"] = self.adapt(frame["local_best_state"].seq, frame["policy"])
        writeline(str(frame["policy"]) + "\n", f"{self.registerName}_Policy")


    def nrpa(self, protein, level, policy, init_level, resume_stack=None):

        if resume_stack is None:
            stack = [
                self._make_frame(level, policy, -2, 1000)
            ]
        else:
            stack = resume_stack
        while len(stack) > 0:
            # Safe checkpoint boundary.
            self._checkpoint_if_needed(stack, protein, init_level)
            frame = stack[-1]
            phase = frame["phase"]
            if phase == "init":
                self.num_mol_count += 1
                if self.num_mol_count >= self.max_nrpa_mol_count:
                    logger.warning(
                        f"NRPA call limit ({self.max_nrpa_mol_count}) reached"
                    )
                    result = self._finish_frame(
                        stack, self.playout(State.new(), frame["policy"])
                    )
                    if result is not None:
                        return result
                    continue
                if frame["level"] == 0:
                    result = self._finish_frame(
                        stack, self.playout(State.new(), frame["policy"])
                    )
                    if result is not None:
                        return result
                    continue
                frame["local_best_state"] = State.new()
                frame["phase"] = "loop_start"
                continue
            if phase == "loop_start":
                elapsed = time.time() - self.start_time
                if (
                    frame["iteration"] >= NRPA_ITERATIONS_PER_LEVEL
                    or (elapsed > self.timeout and self.timeout > 0.0)
                ):
                    result = self._finish_frame(stack, frame["local_best_state"])
                    if result is not None:
                        return result
                    continue
                new_alpha_lip_for_child = max(
                    frame["alpha_lip"], frame["local_best_state_lip"]
                )
                new_beta_kd_for_child = min(
                    frame["beta_kd"], frame["local_best_state_kd"]
                )
                frame["phase"] = "waiting_child"
                child_frame = self._make_frame(
                    frame["level"] - 1,
                    frame["policy"],
                    new_alpha_lip_for_child,
                    new_beta_kd_for_child
                )
                stack.append(child_frame)
                continue
            # Child is currently executing. Normally the top frame
            # will be the child, so this phase is simply preserved
            # for checkpoint.
            if phase == "waiting_child":
                raise RuntimeError(
                    "Invalid NRPA stack: parent is waiting "
                    "for child but no child frame exists."
                )
            if phase == "child_returned":
                new_state = frame["child_result"]
                frame["child_result"] = None
                self._absorb_result(frame, new_state, protein)
                frame["iteration"] += 1
                frame["phase"] = "loop_start"
                continue
            raise RuntimeError(
                f"Unknown NRPA frame phase: {phase}"
            )
        raise RuntimeError(
            "NRPA stack became empty unexpectedly."
        )


def launch_nrpa(protein, level, timeout, register_name):

    expe = NRPA()
    expe.timeout = timeout
    expe.registerName = register_name
    policy = [0.0] * NRPA_POLICY_LENGTH  # starting policy, one weight per move code
    checkpoint = expe.load_checkpoint()
    if checkpoint is not None:
        # After resuming, keep checkpoint refresh active.
        expe.checkpoint_active = True
        expe.last_checkpoint_time = time.time()
        st = expe.nrpa(
            protein,
            level,
            policy,
            level,
            resume_stack=checkpoint["stack"]
        )
    else:
        logger.info(
            "No NRPA checkpoint found. "
            "Starting fresh NRPA search."
        )
        st = expe.nrpa(
            protein,
            level,
            policy,
            level,
            resume_stack=None
        )
    # Top-level search successfully completed; remove the
    # mid-search checkpoint so the next molecule starts fresh.
    checkpoint_path = expe.checkpoint_path
    if expe._get_checkpoint().remove():
        logger.info(
            "NRPA search completed.\n"
            f"Removed completed NRPA checkpoint: {checkpoint_path}"
        )
    return st
