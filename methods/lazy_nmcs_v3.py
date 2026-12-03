from dsmc.tools.sampling import softmaxChoice
from dsmc.tools.result_writer import writeline
from dsmc.tools.checkpoint_utils import SearchCheckpointMixin
from dsmc.constants import CHECKPOINT_INTERVAL

import copy
import logging
import math
import random
import time

logger = logging.getLogger(__name__)

_checkpoint_requested = False

def request_checkpoint():
    global _checkpoint_requested
    _checkpoint_requested = True


def playout(st, heuristic_w):

    # Scoring is expensive (a full AiZynthFinder search), so only do it when
    # the intermediate states will actually be compared.
    consider_non_term = type(st).CONSIDER_NON_TERM
    if consider_non_term:
        best_state = copy.deepcopy(st)
        best_state_score = best_state.score()
    while not st.terminal():
        moves = st.legal_moves()
        if len(moves) == 0:
            return st
        i = int(len(moves) * random.random())
        if heuristic_w != 0.0:
            weights = [heuristic_w * st.heuristic(m) for m in moves]
            i = softmaxChoice(weights)
        mv = moves[i]
        st.play(mv)
        if consider_non_term:
            sc = st.score()
            if sc > best_state_score:
                best_state_score = sc
                best_state = copy.deepcopy(st)
    if consider_non_term:
        return best_state
    return st


# Uses the mean instead of the max as the pruning threshold.
class LazyNMCSv3(SearchCheckpointMixin):

    _checkpoint_suffix = "lazy_nmcs_checkpoint"
    _checkpoint_log_label = "Lazy NMCS"

    def __init__(self):

        self.start_time = time.time()
        # State.score() is -synth_score() <= 0, so start below any real score
        # (0.0 here meant _record_best_yet() never fired).
        self.best_yet = -math.inf
        self.tresh = []
        self.treshmax = []
        self.timeout = 150.0
        self.sliding = 0
        self.registerName = ""
        self.pruned = 0
        self.spared = 0
        self._init_checkpoint_state()

    def _new_frame(self, st, level):

        return {
            "st": st,
            "level": level,
            "best_state": copy.deepcopy(st),
            "best_state_score": -1.0,
            "best_state_lip": -1000.0,
            "moves": None,
            "width": None,
            "move_index": 0,
            "candidate_states": [],
            "candidate_index": 0,
            # possible phases:
            # while_start
            # gen_candidates
            # waiting_child
            # child_returned
            # process_candidates
            # after_for
            "phase": "while_start",
            "child_result": None,
        }


    def _checkpoint_extra_fields(self, stack, r, p, p_budget, heuristic_w, verbose):
        return {
            "r": r,
            "p": p,
            "p_budget": p_budget,
            "heuristic_w": heuristic_w,
            "verbose": verbose,
            "timeout": self.timeout,
            "sliding": self.sliding,
            "best_yet": self.best_yet,
            "tresh": self.tresh,
            "treshmax": self.treshmax,
            "pruned": self.pruned,
            "spared": self.spared,
        }

    def _checkpoint_extra_log_lines(self, stack):
        return [f"Pruned: {self.pruned}  Spared: {self.spared}"]

    def _restore_extra_fields(self, data):
        self.best_yet = data.get("best_yet", -math.inf)
        self.tresh = data.get("tresh", [])
        self.treshmax = data.get("treshmax", [])
        self.pruned = data.get("pruned", 0)
        self.spared = data.get("spared", 0)
        self.sliding = data.get("sliding", self.sliding)

    def _checkpoint_if_needed(
        self,
        stack,
        r,
        p,
        p_budget,
        heuristic_w,
        verbose
    ):

        global _checkpoint_requested
        now = time.time()
        # USR1 has requested the first checkpoint.
        if _checkpoint_requested:
            logger.info(
                "Lazy NMCS checkpoint request received\n"
                "Saving active recursive search..."
            )
            self.checkpoint_active = True
            self.save_checkpoint(
                stack, r, p, p_budget, heuristic_w, verbose
            )
            _checkpoint_requested = False
            return
        # Once USR1 has activated checkpointing,
        # keep refreshing until walltime.
        if self.checkpoint_active:
            if (
                now - self.last_checkpoint_time
                >= CHECKPOINT_INTERVAL
            ):
                self.save_checkpoint(
                    stack, r, p, p_budget, heuristic_w, verbose
                )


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


    def _record_best_yet(self, score, verbose):

        if score <= self.best_yet:
            return
        if verbose:
            logger.info(f" pruned : {self.pruned}  spared : {self.spared}")
        self.best_yet = score
        elapsed = time.time() - self.start_time
        writeline(f"{elapsed} {score}\n", self.registerName)
        if verbose:
            logger.info(f"lazyNMCSv3 best score yet : {score} after {elapsed}")


    def _consider_better(self, frame, new_st, new_st_score, verbose):
        """Lipinskiness tiebreak on a tied score, matching NRPA/revNMCS's convention."""
        if new_st_score > frame["best_state_score"]:
            better = True
            new_st_lip = new_st.lipinskiness()
        elif new_st_score == frame["best_state_score"]:
            new_st_lip = new_st.lipinskiness()
            better = new_st_lip > frame["best_state_lip"]
        else:
            better = False
            new_st_lip = None
        if better:
            frame["best_state"] = new_st
            frame["best_state_score"] = new_st_score
            frame["best_state_lip"] = new_st_lip
            self._record_best_yet(new_st_score, verbose)


    def lazy_nmcs_v3(
        self,
        st,
        level,
        r,
        p,
        p_budget,
        heuristic_w,
        verbose,
        resume_stack=None
    ):

        if resume_stack is None:
            stack = [
                self._new_frame(
                    copy.deepcopy(st),
                    level
                )
            ]
        else:
            stack = resume_stack
        while len(stack) > 0:
            # Safe checkpoint boundary.
            self._checkpoint_if_needed(
                stack, r, p, p_budget, heuristic_w, verbose
            )
            frame = stack[-1]
            current_st = frame["st"]
            phase = frame["phase"]
            # Mirrors the original recursive algorithm's while-loop entry.
            if phase == "while_start":
                if current_st.terminal():
                    final = (
                        frame["best_state"]
                        if type(current_st).CONSIDER_NON_TERM
                        else current_st
                    )
                    result = self._finish_frame(stack, final)
                    if result is not None:
                        return result
                    continue
                moves = current_st.legal_moves()
                elapsed = time.time() - self.start_time
                if (
                    len(moves) == 0
                    or (elapsed > self.timeout and self.timeout > 0.0)
                ):
                    result = self._finish_frame(stack, frame["best_state"])
                    if result is not None:
                        return result
                    continue
                frame["moves"] = moves
                frame["width"] = (
                    p_budget if p_budget != 0 else len(moves)
                )
                frame["move_index"] = 0
                frame["candidate_states"] = []
                frame["phase"] = "gen_candidates"
                continue
            if phase == "gen_candidates":
                if frame["move_index"] >= frame["width"]:
                    frame["candidate_index"] = 0
                    frame["phase"] = "process_candidates"
                    continue
                elapsed = time.time() - self.start_time
                if elapsed > self.timeout and self.timeout > 0.0:
                    result = self._finish_frame(stack, frame["best_state"])
                    if result is not None:
                        return result
                    continue
                moves = frame["moves"]
                index = int(len(moves) * random.random())
                if p_budget == 0:
                    index = frame["move_index"]
                mv = moves[index]
                new_st = copy.deepcopy(current_st)
                new_st.play(mv)
                if frame["level"] <= 1:
                    new_st = playout(new_st, heuristic_w)
                    frame["candidate_states"].append({"w": 0.0, "s": new_st})
                else:
                    eval_scores = 0.0
                    if p != 0:
                        for _ in range(p):
                            eval_st = copy.deepcopy(new_st)
                            eval_st = playout(eval_st, heuristic_w)
                            eval_sc = eval_st.score()
                            eval_scores += eval_sc
                            self._consider_better(frame, eval_st, eval_sc, verbose)
                        eval_score = eval_scores / p
                    else:
                        eval_score = new_st.score()
                    idx = len(current_st.seq)
                    if len(self.treshmax) < idx + 1:
                        self.treshmax.append(eval_score)
                    else:
                        if self.treshmax[idx] < eval_score:
                            self.treshmax[idx] = eval_score
                    if len(self.tresh) < idx + 1:
                        self.tresh.append({"val": 0.0, "n": 0.0})
                    m = self.tresh[idx]
                    if self.sliding == 0:
                        m["val"] = (
                            (m["val"] * m["n"] + eval_score)
                            / (m["n"] + 1.0)
                        )
                    else:
                        s = float(self.sliding)
                        if s > m["n"]:
                            s = m["n"]
                        m["val"] = (
                            m["val"] * s / (s + 1.0)
                            + eval_score / (s + 1.0)
                        )
                    m["n"] += 1.0
                    frame["candidate_states"].append(
                        {"w": eval_score, "s": new_st}
                    )
                frame["move_index"] += 1
                continue
            # Child is currently executing. Normally the top frame
            # will be the child, so this phase is simply preserved
            # for checkpoint.
            if phase == "waiting_child":
                raise RuntimeError(
                    "Invalid lazy NMCS stack: parent is waiting "
                    "for child but no child frame exists."
                )
            if phase == "child_returned":
                new_st = frame["child_result"]
                frame["child_result"] = None
                new_st_score = new_st.score()
                self._consider_better(frame, new_st, new_st_score, verbose)
                frame["candidate_index"] += 1
                frame["phase"] = "process_candidates"
                continue
            if phase == "process_candidates":
                if frame["candidate_index"] >= len(frame["candidate_states"]):
                    frame["phase"] = "after_for"
                    continue
                candidate = frame["candidate_states"][frame["candidate_index"]]
                new_st = candidate["s"]
                if frame["level"] > 1:
                    idx = len(current_st.seq)
                    m = self.tresh[idx]
                    threshold = (
                        m["val"] + (self.treshmax[idx] - m["val"]) * r
                    )
                    if candidate["w"] < threshold:
                        self.pruned += 1
                        new_st = playout(new_st, heuristic_w)
                    else:
                        self.spared += 1
                        frame["phase"] = "waiting_child"
                        child_frame = self._new_frame(
                            new_st, frame["level"] - 1
                        )
                        stack.append(child_frame)
                        continue
                new_st_score = new_st.score()
                self._consider_better(frame, new_st, new_st_score, verbose)
                frame["candidate_index"] += 1
                continue
            # Original code after: for candidate in candidate_states:
            if phase == "after_for":
                # No candidate this iteration beat best_state's initial
                # score, so it never grew past current_st's own length;
                # there is no "next move" to play.
                if len(frame["best_state"].seq) == len(current_st.seq):
                    result = self._finish_frame(
                        stack, frame["best_state"]
                    )
                    if result is not None:
                        return result
                    continue
                current_st.play(
                    frame["best_state"].seq[len(current_st.seq)]
                )
                frame["phase"] = "while_start"
                continue
            raise RuntimeError(
                f"Unknown lazy NMCS frame phase: {phase}"
            )
        raise RuntimeError(
            "Lazy NMCS stack became empty unexpectedly."
        )


def launch_lazy_nmcs_v3(
    init_state,
    level,
    r,
    p,
    p_budget,
    heuristic_w,
    timeout,
    sliding,
    verbose,
    register_name
):

    expe = LazyNMCSv3()
    expe.timeout = timeout
    expe.sliding = sliding
    expe.registerName = register_name
    checkpoint = expe.load_checkpoint()
    if checkpoint is not None:
        # After resuming, keep checkpoint refresh active.
        expe.checkpoint_active = True
        expe.last_checkpoint_time = time.time()
        st = expe.lazy_nmcs_v3(
            init_state,
            level,
            r,
            p,
            p_budget,
            heuristic_w,
            verbose,
            resume_stack=checkpoint["stack"]
        )
    else:
        logger.info(
            "No lazy NMCS checkpoint found. "
            "Starting fresh lazy NMCS search."
        )
        st = expe.lazy_nmcs_v3(
            init_state,
            level,
            r,
            p,
            p_budget,
            heuristic_w,
            verbose,
            resume_stack=None
        )
    # Top-level search successfully completed; remove the
    # mid-search checkpoint so the next molecule starts fresh.
    checkpoint_path = expe.checkpoint_path
    if expe._get_checkpoint().remove():
        logger.info(
            "Lazy NMCS search completed.\n"
            f"Removed completed lazy NMCS checkpoint: {checkpoint_path}"
        )
    return st
