from dsmc.tools.sampling import softmaxChoice
from dsmc.tools.result_writer import writeline
from dsmc.tools.checkpoint_utils import SearchCheckpointMixin
from dsmc.constants import CHECKPOINT_INTERVAL, NMCS_LEAF_POOL_SIZE

import atexit
import copy
import logging
import math
import os
import random
import signal
import time

from multiprocessing import get_context

logger = logging.getLogger(__name__)

_checkpoint_requested = False

# Which per-node reward backend _evaluate_candidate uses inside the
# NMCS search loop:
#   "docking"   -> State.kd_score(protein)   (expensive, subprocess-based)
#   "synthesis" -> State.synth_score()       (cheap, capped AiZynthFinder search)
# Both must preserve "lower score = better candidate", since
# _evaluate_candidate and _consider_terminal_candidate compare with <.
# todo move this to constants
SCORING_BACKEND = os.environ.get("DSMC_SCORING_BACKEND", "synthesis")


def request_checkpoint():
    global _checkpoint_requested
    _checkpoint_requested = True


_pool = None


def _init_worker():
    # "spawn" workers start with default signal dispositions, and the default
    # for SIGUSR1 is to terminate. Slurm may deliver USR1 to every process of
    # the job; only the main process handles it (run_search.handle_usr1).
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)


def _get_pool():
    """One worker pool for the whole process, created on first use.

    Each worker lazily loads AiZynthFinder (slow) and keeps its own
    synthesis score cache, so recreating the pool for every molecule threw
    both away. "spawn", not the platform default (Linux's default is "fork",
    which is unsafe to mix with AiZynthFinder's native-library state
    (numpy/onnxruntime) if it's already loaded in the parent at fork time -
    spawn always starts each worker from a clean interpreter instead.
    """
    global _pool
    if _pool is None:
        _pool = get_context("spawn").Pool(
            processes=NMCS_LEAF_POOL_SIZE, initializer=_init_worker
        )
        atexit.register(_close_pool)
    return _pool


def _close_pool():
    global _pool
    if _pool is not None:
        _pool.terminate()
        _pool.join()
        _pool = None


def _score_leaf_move(args):
    """Runs in a worker process (see revNMCS._evaluate_leaf_moves_parallel):
    one random playout from new_st, then one score call. These are the
    two expensive, mutually-independent parts of evaluating a level<=1
    move, so they're the unit of work handed to the pool - everything
    else (updating frame/best-terminal bookkeeping) still happens back
    in the main process once every move in the batch has returned.

    seed seeds a private random.Random for this task instead of using
    the global random module, so sibling tasks don't share RNG state
    across processes; the caller draws it from the main process's own
    random state (in move order) before dispatch, so that state still
    advances deterministically once per move - a checkpoint saved right
    after this batch won't replay randomness already spent on it.
    """
    new_st, heuristic_w, protein, register_name, seed = args
    rng = random.Random(seed)

    while not new_st.terminal():
        moves = new_st.legal_moves()
        if len(moves) == 0:
            break
        i = int(len(moves) * rng.random())
        if heuristic_w != 0.0:
            weights = [heuristic_w * new_st.heuristic(m) for m in moves]
            i = softmaxChoice(weights, rng=rng)
        new_st.play(moves[i])

    start = time.perf_counter()
    if SCORING_BACKEND == "synthesis":
        score = new_st.synth_score()
    else:
        score = new_st.kd_score(protein)
    elapsed = time.perf_counter() - start
    writeline(f"{SCORING_BACKEND} {elapsed}\n", f"{register_name}_scoring_time")

    return new_st, new_st.lipinskiness(), score


class revNMCS(SearchCheckpointMixin):

    _checkpoint_suffix = "nmcs_checkpoint"
    _checkpoint_log_label = "NMCS"

    def __init__(self):

        self.best_yet = -1000.0
        self.timeout = -1.0
        self.registerName = ""
        self.start_time = time.time()
        self._init_checkpoint_state()
        # Best terminal molecule found during this ONE NMCS search.
        # These values are also stored in new checkpoints.
        self.best_terminal_state = None
        self.best_terminal_lip = -1000.0
        self.best_terminal_kd = 1000.0
        # Set by launch_nmcs() to a persistent worker Pool (or left None
        # to use the original one-move-at-a-time loop).
        self.pool = None


    def _consider_terminal_candidate(
        self,
        st,
        lip_score,
        kd_score
    ):

        if not st.terminal():
            return
        if not isinstance(kd_score, (int, float)):
            return
        if not math.isfinite(kd_score):
            return
        try:
            if hasattr(st, "valid_final_smiles"):
                smile = st.valid_final_smiles()
            else:
                smile = st.smile_to_smile(st.SMILE)
        except Exception:
            smile = None
        if smile is None:
            return
        # Top-level DrugSynthMC selection primarily uses
        # Lipinskiness. Docking score breaks a Lipinski tie.
        better = (
            self.best_terminal_state is None
            or lip_score > self.best_terminal_lip
            or (
                math.isclose(
                    lip_score,
                    self.best_terminal_lip,
                    rel_tol=1e-12,
                    abs_tol=1e-12
                )
                and kd_score < self.best_terminal_kd
            )
        )
        if better:
            self.best_terminal_state = copy.deepcopy(st)
            self.best_terminal_lip = lip_score
            self.best_terminal_kd = kd_score
            logger.info(
                "New best terminal candidate: "
                f"{smile} "
                f"lip={lip_score} "
                f"kd={kd_score}"
            )


    def playout(self, st, heuristic_w):

        while not st.terminal():
            moves = st.legal_moves()
            if len(moves) == 0:
                break
            i = int(len(moves) * random.random())
            if heuristic_w != 0.0:
                weights = [
                    heuristic_w * st.heuristic(m)
                    for m in moves
                ]
                i = softmaxChoice(weights)
            mv = moves[i]
            st.play(mv)
        return st


    def _new_frame(self, st, level):

        return {
            "st": st,
            "level": level,
            "best_state": copy.deepcopy(st),
            "best_state_lip": -1000,
            "best_state_kd": 1000,
            "moves": None,
            "move_index": 0,
            # possible phases:
            # while_start
            # for_moves
            # waiting_child
            # child_returned
            # after_for
            "phase": "while_start",
            "child_result": None,
        }


    def _checkpoint_extra_fields(self, stack, protein, heuristic_w, verbose, initial_level):
        return {
            "protein": protein,
            "heuristic_w": heuristic_w,
            "verbose": verbose,
            "initial_level": initial_level,
            "timeout": self.timeout,
            "best_terminal_state": self.best_terminal_state,
            "best_terminal_lip": self.best_terminal_lip,
            "best_terminal_kd": self.best_terminal_kd,
        }

    def _checkpoint_extra_log_lines(self, stack):
        if len(stack) == 0:
            return []
        top = stack[-1]
        try:
            smile = top["st"].smile_to_smile(top["st"].SMILE)
        except Exception:
            smile = "<unable to display>"
        return [f"Current NMCS level: {top['level']}", f"Current state: {smile}"]

    def _restore_extra_fields(self, data):
        self.best_terminal_state = data.get("best_terminal_state", None)
        self.best_terminal_lip = data.get("best_terminal_lip", -1000.0)
        self.best_terminal_kd = data.get("best_terminal_kd", 1000.0)

    def _checkpoint_if_needed(
        self,
        stack,
        protein,
        heuristic_w,
        verbose,
        initial_level
    ):

        global _checkpoint_requested
        now = time.time()
        # USR1 has requested the first checkpoint.
        if _checkpoint_requested:
            logger.info(
                "NMCS checkpoint request received\n"
                "Saving active recursive search..."
            )
            self.checkpoint_active = True
            self.save_checkpoint(
                stack,
                protein,
                heuristic_w,
                verbose,
                initial_level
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
                    stack,
                    protein,
                    heuristic_w,
                    verbose,
                    initial_level
                )


    def _score_state(self, new_st, protein):
        """Per-node reward: docking affinity or synthesis-feasibility score, per SCORING_BACKEND."""
        start = time.perf_counter()
        if SCORING_BACKEND == "synthesis":
            score = new_st.synth_score()
        else:
            score = new_st.kd_score(protein)
        elapsed = time.perf_counter() - start
        writeline(
            f"{SCORING_BACKEND} {elapsed}\n",
            f"{self.registerName}_scoring_time"
        )
        return score


    def _apply_scored_candidate(
        self,
        frame,
        new_st,
        new_st_lip,
        new_st_kd,
        initial_level
    ):

        # Keep only the best terminal candidate encountered.
        # Nothing is written here; NMCS continues searching.
        self._consider_terminal_candidate(
            new_st,
            new_st_lip,
            new_st_kd
        )
        writeline(
            str(
                new_st.smile_to_smile(
                    new_st.SMILE
                )
            )
            + " "
            + str(new_st_kd)
            + "\n",
            f"{self.registerName}_dock"
        )
        level = frame["level"]
        if (
            (
                level <= initial_level - 1
                and new_st_kd
                < frame["best_state_kd"]
            )
            or
            (
                level == initial_level
                and new_st_lip
                > frame["best_state_lip"]
            )
        ):
            frame["best_state"] = new_st
            frame["best_state_kd"] = new_st_kd
            frame["best_state_lip"] = new_st_lip


    def _evaluate_candidate(
        self,
        frame,
        new_st,
        protein,
        initial_level
    ):

        new_st_lip = new_st.lipinskiness()
        new_st_kd = self._score_state(new_st, protein)
        self._apply_scored_candidate(
            frame,
            new_st,
            new_st_lip,
            new_st_kd,
            initial_level
        )


    def _evaluate_leaf_moves_parallel(
        self,
        frame,
        current_st,
        protein,
        heuristic_w,
        initial_level
    ):
        """Batch version of _evaluate_candidate for a level<=1 frame's
        not-yet-processed moves: builds each move's post-move state, then
        runs playout+score for all of them via self.pool instead of one
        at a time, before folding every result into frame/best-terminal
        bookkeeping sequentially (that part is cheap and order doesn't
        matter - comparisons below only ever pick a single best, same as
        the one-move-at-a-time loop).
        """

        pending_moves = frame["moves"][frame["move_index"]:]
        tasks = []
        for mv in pending_moves:
            new_st = copy.deepcopy(current_st)
            new_st.play(mv)
            # Consumed from this process's own random state, in move
            # order, so that state keeps advancing deterministically
            # once per move even though the actual playout now runs in
            # a different process.
            seed = random.getrandbits(63)
            tasks.append(
                (new_st, heuristic_w, protein, self.registerName, seed)
            )

        results = self.pool.map(_score_leaf_move, tasks)

        for new_st, new_st_lip, new_st_kd in results:
            self._apply_scored_candidate(
                frame,
                new_st,
                new_st_lip,
                new_st_kd,
                initial_level
            )


    def _finish_frame(
        self,
        stack,
        result_state,
        write_result=True
    ):

        frame = stack.pop()
        if write_result:
            if (
                frame["best_state_kd"] != 1000
                # todo So the lip != -2 half of this guard is almost always True regardless of whether a real candidate was ever found
                and frame["best_state_lip"] != -2
            ):
                smile = frame["best_state"].smile_to_smile(
                    frame["best_state"].SMILE
                )
                writeline(
                    str(
                        time.time()
                        - self.start_time
                    )
                    + " "
                    + smile
                    + " "
                    + str(
                        frame["best_state_lip"]
                    )
                    + " "
                    + str(
                        frame["best_state_kd"]
                    )
                    + "\n",
                    f"{self.registerName}_nmcs_frames"
                )
        # Return to parent frame.
        if len(stack) > 0:
            parent = stack[-1]
            parent["child_result"] = result_state
            parent["phase"] = "child_returned"
            return None
        # Top-level NMCS finished.
        # Return exactly ONE selected terminal molecule when one
        # was found during this complete NMCS search.
        if self.best_terminal_state is not None:
            return copy.deepcopy(self.best_terminal_state)
        return result_state


    def nmcs(
        self,
        protein,
        st,
        level,
        heuristic_w,
        verbose: bool,
        initial_level,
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
                stack,
                protein,
                heuristic_w,
                verbose,
                initial_level
            )
            frame = stack[-1]
            current_st = frame["st"]
            phase = frame["phase"]
            # Mirrors the original recursive algorithm's while-loop entry.
            if phase == "while_start":
                if current_st.terminal():
                    result = self._finish_frame(
                        stack,
                        current_st,
                        write_result=True
                    )
                    if result is not None:
                        return result
                    continue
                moves = current_st.legal_moves()
                if len(moves) == 0:
                    result = self._finish_frame(
                        stack,
                        current_st,
                        write_result=True
                    )
                    if result is not None:
                        return result
                    continue
                frame["moves"] = moves
                frame["move_index"] = 0
                frame["phase"] = "for_moves"
                continue
            if phase == "for_moves":
                # Finished evaluating every legal move.
                if (
                    frame["move_index"]
                    >= len(frame["moves"])
                ):
                    frame["phase"] = "after_for"
                    continue
                # Preserve original timeout behaviour.
                if (
                    self.timeout > 0.0
                    and
                    (
                        time.time()
                        - self.start_time
                    ) > self.timeout
                ):
                    result = self._finish_frame(
                        stack,
                        frame["best_state"],
                        write_result=False
                    )
                    if result is not None:
                        return result
                    continue
                # Level<=1: every remaining move is an independent
                # playout+score, so when a pool is available evaluate
                # them all at once instead of one at a time.
                if frame["level"] <= 1 and self.pool is not None:
                    self._evaluate_leaf_moves_parallel(
                        frame,
                        current_st,
                        protein,
                        heuristic_w,
                        initial_level
                    )
                    frame["move_index"] = len(frame["moves"])
                    continue
                mv = frame["moves"][
                    frame["move_index"]
                ]
                new_st = copy.deepcopy(
                    current_st
                )
                new_st.play(mv)
                # Level 1: normal playout.
                if frame["level"] <= 1:
                    new_st = self.playout(
                        new_st,
                        heuristic_w
                    )
                    self._evaluate_candidate(
                        frame,
                        new_st,
                        protein,
                        initial_level
                    )
                    frame["move_index"] += 1
                    continue
                # Higher level: original recursive nmcs(...) call.
                frame["phase"] = "waiting_child"
                child_frame = self._new_frame(
                    new_st,
                    frame["level"] - 1
                )
                stack.append(
                    child_frame
                )
                continue
            # Child is currently executing. Normally the top frame
            # will be the child, so this phase is simply preserved
            # for checkpoint.
            if phase == "waiting_child":
                # If this frame is top-of-stack while still
                # waiting, something is inconsistent.
                raise RuntimeError(
                    "Invalid NMCS stack: parent is waiting "
                    "for child but no child frame exists."
                )
            if phase == "child_returned":
                new_st = frame[
                    "child_result"
                ]
                frame["child_result"] = None
                self._evaluate_candidate(
                    frame,
                    new_st,
                    protein,
                    initial_level
                )
                frame["move_index"] += 1
                frame["phase"] = "for_moves"
                continue
            # Original code after: for mv in moves:
            if phase == "after_for":
                if (
                    len(frame["best_state"].seq)
                    ==
                    len(current_st.seq)
                ):
                    result = self._finish_frame(
                        stack,
                        current_st,
                        write_result=True
                    )
                    if result is not None:
                        return result
                    continue
                next_move_index = len(
                    current_st.seq
                )
                current_st.play(
                    frame["best_state"].seq[
                        next_move_index
                    ]
                )
                st_smile = (
                    current_st.smile_to_smile(
                        current_st.SMILE
                    )
                )
                writeline(
                    str(
                        time.time()
                        - self.start_time
                    )
                    + " "
                    + st_smile
                    + " "
                    + str(
                        frame["best_state_lip"]
                    )
                    + " "
                    + str(
                        frame["best_state_kd"]
                    )
                    + "\n",
                    f"{self.registerName}_sc"
                )
                frame["phase"] = "while_start"
                continue
            raise RuntimeError(
                f"Unknown NMCS frame phase: {phase}"
            )
        raise RuntimeError(
            "NMCS stack became empty unexpectedly."
        )


def launch_nmcs(
    protein,
    init_st,
    level,
    heuristic_w,
    verbose,
    timeout,
    register_name
):

    logger.info(f"NMCS scoring backend: {SCORING_BACKEND}")
    expe = revNMCS()
    expe.timeout = timeout
    expe.registerName = register_name

    # Leaf-level (level<=1) moves get evaluated in parallel only for the
    # "synthesis" backend. The "docking" backend's ligand-prep step
    # (dsmc.docking.docking.prepare_ligand) writes to a path keyed only by
    # protein+SMILES with no per-worker uniqueness, so two pool workers
    # scoring the same SMILES concurrently could race on that file; until
    # that's fixed separately, the docking backend keeps the original
    # one-move-at-a-time loop (self.pool stays None).
    pool = None
    if SCORING_BACKEND == "synthesis" and NMCS_LEAF_POOL_SIZE > 1:
        pool = _get_pool()
    expe.pool = pool

    checkpoint = expe.load_checkpoint()
    if checkpoint is not None:
        # After resuming, keep checkpoint refresh active.
        expe.checkpoint_active = True
        expe.last_checkpoint_time = time.time()
        st = expe.nmcs(
            protein,
            init_st,
            level,
            heuristic_w,
            verbose,
            level,
            resume_stack=checkpoint["stack"]
        )
    else:
        logger.info(
            "No NMCS checkpoint found. "
            "Starting fresh NMCS search."
        )
        st = expe.nmcs(
            protein,
            init_st,
            level,
            heuristic_w,
            verbose,
            level,
            resume_stack=None
        )

    # Top-level search successfully completed; remove the
    # mid-search checkpoint so the next molecule starts fresh.
    checkpoint_path = expe.checkpoint_path
    if expe._get_checkpoint().remove():
        logger.info(
            "NMCS search completed.\n"
            f"Removed completed NMCS checkpoint: {checkpoint_path}"
        )
    return st
