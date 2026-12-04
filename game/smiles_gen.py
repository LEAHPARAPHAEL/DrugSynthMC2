import json
import logging
import math
import re

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from game.rules import ATOM_COVALENCE, ATOMS, LEGAL_BONDS, NUMBERS
from settings.config import GameConfig

logger = logging.getLogger(__name__)

_ATOM_SET = frozenset(ATOMS)         # hot paths test membership many times per move
_NUMBER_SET = frozenset(NUMBERS)
_ABSTRACT_ATOM = {a: 'a' for a in ATOMS}   # see State._finish_key

# S(=O)(=O) -> U
# S(=O) -> M
# Cl -> L
# C(F)(F)(F) -> W


def load_ngrams(path):
    """The n-gram table of the move heuristic: {context: {next move: probability}}."""
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"n-gram file not found: {path} (set `ngrams_file` / `paths.ngrams_dir` in the config)"
        ) from None


def configure(config):
    """Install the game settings of `config` (a settings.config.Config) in this process:
    the rule parameters of `config.game` and the n-gram table `config.ngrams_path()`.
    Every entry point calls it once at start, and every pool worker at its start
    (search.base.setup_process); until then State uses the GameConfig defaults and an
    empty n-gram table (uniform random moves)."""
    game = config.game
    State.NGRAM_LEN = game.ngram_len
    State.PRUNING_MOVE_TR = game.pruning_move_tr
    State.MIN_RING_LEN = game.min_ring_len
    State.MAX_RING_LEN = game.max_ring_len
    State.UNOBSERVED_MOVE_LOG_SCORE = game.unobserved_move_log_score
    State.NGRAMS = load_ngrams(config.ngrams_path())


class MoveType(IntEnum):
    """Move-type code stored on Move.move_type."""
    CLOSE_RING = 0
    CLOSE_BRANCH = 1
    OPEN_BRANCH = 2
    ADD_DOUBLE_BOND = 3
    ADD_TRIPLE_BOND = 4
    OPEN_RING = 5

    ADD_ATOM_C = 6
    ADD_ATOM_O = 7
    ADD_ATOM_N = 8
    ADD_ATOM_F = 9
    ADD_ATOM_S = 10
    ADD_ATOM_P = 11  # declared but never generated as a legal move
    ADD_ATOM_U = 12  # S(=O)(=O)
    ADD_ATOM_M = 13  # S(=O)
    ADD_ATOM_L = 14  # chlorine
    ADD_ATOM_W = 15  # C(F)(F)(F)


@dataclass(eq=True)
class Move:
    """A single legal move. move_type is a MoveType code."""

    atom: str
    double_bond: bool
    triple_bond: bool
    open_branch: bool
    close_branch: bool
    ring: int

    move_type: Optional[int] = field(default=None, compare=False)

    def __hash__(self):
        return hash((self.atom, self.double_bond, self.triple_bond, self.open_branch, self.close_branch, self.ring))


class State:
    """The molecule under construction and its move generator (SMILES vocabulary of
    game/rules.py).

    Legal moves are produced in three layers (details and the design choices of the
    rules: game/CLAUDE.md):

    1. `_rule_moves()`: what the chemistry/syntax rules allow here (valence, bond
       whitelist, ring sizes, branch and ring bookkeeping, `finish_asap` mode).
    2. finishability: of those, only the moves after which the molecule can still be
       FINISHED, i.e. closed into a complete SMILES (no open ring or branch, no pending
       bond) using only moves of the finish mode. By induction every reachable state is
       finishable, so a state without legal moves is always a complete molecule: the
       generator never ends in a dead end.
    3. n-gram pruning of rare moves (never empties the list).
    """

    # 'P' is intentionally absent: MoveType.ADD_ATOM_P exists but is never
    # generated as a legal move, matching the original implementation.
    ATOM_CANDIDATES = ['C', 'O', 'F', 'N', 'S', 'U', 'M', 'L', 'W']
    ATOM_MOVE_TYPES = {
        'C': MoveType.ADD_ATOM_C,
        'O': MoveType.ADD_ATOM_O,
        'N': MoveType.ADD_ATOM_N,
        'F': MoveType.ADD_ATOM_F,
        'S': MoveType.ADD_ATOM_S,
        'P': MoveType.ADD_ATOM_P,
        'U': MoveType.ADD_ATOM_U,
        'M': MoveType.ADD_ATOM_M,
        'L': MoveType.ADD_ATOM_L,
        'W': MoveType.ADD_ATOM_W,
    }
    # Ring-size preference used by heuristic() when closing a ring; values
    # are log-probabilities derived from this model's own closure stats.
    RING_SIZE_LOG_PROBS = {
        5: math.log(0.595046 / (0.595046 + 1.958514 + 0.053870)),
        6: math.log(1.958514 / (1.958514 + 0.053870)),
        7: math.log(1.0),
    }
    ATOM_COVALENCE: dict = ATOM_COVALENCE
    # Free valence an atom needs for a ring to be opened on it. 3 is what the generator has
    # always done (carbons with one bond so far); the Rust original of the generator had the
    # ring opening in the double-bond block, i.e. 2. See game/CLAUDE.md.
    RING_OPEN_MIN_COVALENCE: int = 3
    # Game settings: the GameConfig defaults until configure() installs those of the run.
    NGRAMS: dict = {}
    NGRAM_LEN: int = GameConfig.ngram_len
    PRUNING_MOVE_TR: float = GameConfig.pruning_move_tr
    MIN_RING_LEN: int = GameConfig.min_ring_len
    MAX_RING_LEN: int = GameConfig.max_ring_len
    UNOBSERVED_MOVE_LOG_SCORE: float = GameConfig.unobserved_move_log_score

    @classmethod
    def new(cls):
        return cls()

    def __init__(self):

        self.tokens = ['C']
        self.nesting_open_atom = ['C']
        self.nesting_open_covalence = [4]
        self.nesting_cycle_to_close = [0]
        self.open_cycles = []
        self.closed_cycles = 0
        self.seq = []
        self.open_branch_asap = False
        self.finish_asap = False
        # Memos; play() is the only thing that changes the state they depend on,
        # so it resets them (see _reset_memos).
        self._reset_memos()

    def _reset_memos(self):
        self._legal_cache = None   # legal moves
        self._prior_cache = None   # heuristic log-score of each legal move, same order
        self._smiles_cache = None
        self._graph_cache = None   # molecular graph of the tokens (see _ring_graph)

    def clone(self) -> "State":
        """Independent copy, much cheaper than copy.deepcopy: the lists are copied,
        the (never mutated after creation) Move objects and the memos are shared."""
        other = State.__new__(State)
        other.__dict__.update(self.__dict__)
        other.tokens = self.tokens[:]
        other.nesting_open_atom = self.nesting_open_atom[:]
        other.nesting_open_covalence = self.nesting_open_covalence[:]
        other.nesting_cycle_to_close = self.nesting_cycle_to_close[:]
        other.open_cycles = self.open_cycles[:]
        other.seq = self.seq[:]
        return other

    def __getstate__(self):
        # Pickles (checkpoints, pool tasks) carry the game, not its memos.
        state = self.__dict__.copy()
        for name in ("_legal_cache", "_prior_cache", "_smiles_cache", "_graph_cache"):
            state[name] = None
        return state

    def _finish_key(self) -> tuple:
        """Everything the finish-mode rules read, and nothing else: the tokens with each atom letter
        replaced by `a` (the rules, `backtrack_ring` and the ring graph only count atoms), plus the
        bookkeeping lists, which hold the atom that matters at each open branch level (the one the
        next bond is checked against) and the free valences. Two states with the same key have the
        same finish-mode moves, now and after any sequence of moves, so they are finishable or not
        together; the many orders in which a ring body can be filled with different atoms collapse
        into a few keys. The tests compare the memoized answer with the plain search."""
        return (tuple([_ABSTRACT_ATOM.get(t, t) for t in self.tokens]), tuple(self.nesting_open_atom),
                tuple(self.nesting_open_covalence), tuple(self.nesting_cycle_to_close),
                tuple(self.open_cycles), self.closed_cycles, self.open_branch_asap)

    def terminal(self) -> bool:

        return len(self.legal_moves()) == 0

    def _ring_graph(self) -> tuple:
        """(adjacency, current atom, parent atoms, openers) of the molecule written so far.
        Atoms are numbered in writing order; the bonds are the chain bonds, the branches
        and the ring bonds already closed (an open ring has no bond yet). `current` is the
        atom the next token attaches to, `parents` the atoms the enclosing branches hang
        from, `openers` maps each open ring digit to the atom that carries it. A ring digit
        written right after '(' belongs to the atom before the '(' (the final SMILES
        turns `(3)` into `3`), which this bookkeeping reproduces. Memoized per state."""
        if self._graph_cache is None:
            adjacency, current, parents, openers = [], None, [], {}
            for token in self.tokens:
                if token in _ATOM_SET:
                    adjacency.append([])
                    index = len(adjacency) - 1
                    if current is not None:
                        adjacency[current].append(index)
                        adjacency[index].append(current)
                    current = index
                elif token == '(':
                    parents.append(current)
                elif token == ')':
                    current = parents.pop()
                elif token in _NUMBER_SET:
                    if token in openers:
                        other = openers.pop(token)
                        adjacency[current].append(other)
                        adjacency[other].append(current)
                    else:
                        openers[token] = current
            self._graph_cache = (adjacency, current, parents, openers)
        return self._graph_cache

    @staticmethod
    def _distances(adjacency: list, source: int, extra: Optional[list] = None) -> list:
        """Breadth-first distances from `source` (None = unreachable). `extra` is a list of atoms
        that are all linked to one imaginary atom, i.e. at distance 2 from each other."""
        count = len(adjacency)
        hub = count if extra else None
        distance = [None] * (count + (1 if extra else 0))
        distance[source] = 0
        queue = [source]
        for x in queue:
            neighbours = adjacency[x] if x < count else extra
            for y in neighbours:
                if distance[y] is None:
                    distance[y] = distance[x] + 1
                    queue.append(y)
            if extra and x in extra and distance[hub] is None:
                distance[hub] = distance[x] + 1
                queue.append(hub)
        return distance

    def ring_size(self, ring) -> int:
        """Size of the ring that closing `ring` (an open ring digit) at the current atom would
        form: the shortest cycle through the new bond, measured on the molecular graph. (Not
        the number of atoms written since the digit: an inner ring that is already closed is
        a shortcut, so a fused ring is smaller than the text between its digits.)"""
        adjacency, current, _, openers = self._ring_graph()
        distance = self._distances(adjacency, openers[str(ring)])[current]
        return 10 ** 6 if distance is None else distance + 1

    def ring_unclosable(self) -> bool:
        """True if some open ring can no longer be closed within MAX_RING_LEN atoms, whatever
        is written next. Only valid once no new ring can be opened (finish mode), which is
        where `finishable` uses it: every future atom hangs from the current atom or from a
        parent of the enclosing branches, and the only way to get closer to a ring's opener
        is to close a ring opened after it, which links an atom to that ring's opener. Both
        are taken into account (the latter pessimistically: all those atoms are put two
        steps apart), so a ring is only declared unclosable when it really is. This is what
        keeps the finish-mode search finite when a ring has outgrown the limit."""
        adjacency, current, parents, openers = self._ring_graph()
        for i, ring in enumerate(self.open_cycles):
            # The branch forced right after a ring is opened cannot be closed before the ring is, so
            # the atoms its enclosing branches hang from (the ring's own opening atom included) can
            # not be reached again while the ring is open: only the parents of deeper branches can.
            marked = self.nesting_cycle_to_close.index(ring) if ring in self.nesting_cycle_to_close else len(parents)
            attach = [current] + parents[marked:]
            later = [openers[str(r)] for r in self.open_cycles[i + 1:]]
            distance = self._distances(adjacency, openers[str(ring)], (attach + later) if later else None)
            near = [distance[a] for a in attach if distance[a] is not None]
            far = [distance[a] for a in later if distance[a] is not None]
            if not ((near and min(near) + 1 <= self.MAX_RING_LEN) or (far and min(far) + 2 <= self.MAX_RING_LEN)):
                return True
        return False

    def backtrack_ring(self, tokens: list, last_open_cycle: str) -> tuple:

        cycle_length = 0
        left_current_nesting_level = 0
        right_current_nesting_level = 0
        left_chain = []
        right_chain = []
        left_chain_id = []
        right_chain_id = []
        # would_be_made_rigid = []
        cycle_encountered = False
        improper_atoms = 0
        active_subcycles = []
        bond_cost = 1
        for i in range(len(tokens)):
            indice = len(tokens) - 1 - i
            if tokens[indice] == last_open_cycle:
                cycle_encountered = True # ring opened
                if tokens[indice-1] == '=':
                    bond_cost = 2 # the current nesting atom is to be connected to a double bond to close the ring
            if tokens[indice] in NUMBERS:
                if tokens[indice] in active_subcycles:
                    active_subcycles.pop()
                else:
                    active_subcycles.append(tokens[indice])
            if tokens[indice] == ')':
                right_current_nesting_level -= 1
                if cycle_encountered:
                    left_current_nesting_level -= 1
            if tokens[indice] == '(':
                right_current_nesting_level += 1
                if right_current_nesting_level > 0:
                    right_current_nesting_level = 0
                if cycle_encountered:
                    left_current_nesting_level += 1
                    if left_current_nesting_level > 0:
                        left_current_nesting_level = 0
            if tokens[indice] in ATOMS:
                if left_current_nesting_level == 0 and right_current_nesting_level == 0 and cycle_encountered:
                    chain = right_chain.copy()
                    chain_id = right_chain_id.copy()
                    for i in range(len(left_chain)):
                        chain.append(left_chain[-1-i])
                        chain_id.append(left_chain_id[-1-i])
                    aromatic = True
                    last_equal = 1
                    if len(chain) != 0 and chain[0] == '=':
                        last_equal = 0
                    double_count = 0
                    atom_count = 1
                    for i in range(len(chain)):
                        c = chain[i]
                        if c == '=':
                            # would_be_made_rigid.pop()
                            double_count += 1
                            if last_equal < 2:
                                aromatic = False
                            if last_equal > 2:
                                aromatic = False
                            last_equal = 0
                        if c in ATOMS:
                            last_equal += 1
                            atom_count += 1
                            # would_be_made_rigid.append(chain_id[i])
                    if double_count * 2 < atom_count -1:
                        aromatic = False
                    # if not aromatic:
                        # would_be_made_rigid = []
                    # return (cycle_length+1, aromatic, would_be_made_rigid, cycle_length - improper_atoms, bond_cost)
                    return (cycle_length+1, aromatic, cycle_length - improper_atoms, bond_cost)
                if left_current_nesting_level == 0 and cycle_encountered:
                    left_chain.append(tokens[indice])
                    left_chain_id.append(indice)
                    cycle_length += 1
                    if len(active_subcycles) > 0:
                        improper_atoms += 1
                if right_current_nesting_level == 0:
                    right_chain.append(tokens[indice])
                    right_chain_id.append(indice)
                    cycle_length += 1
                    if len(active_subcycles) > 0:
                        improper_atoms += 1
            if tokens[indice] == '=':
                if left_current_nesting_level == 0 and cycle_encountered:
                    left_chain.append(tokens[indice])
                    left_chain_id.append(indice)
                if right_current_nesting_level == 0:
                    right_chain.append(tokens[indice])
                    right_chain_id.append(indice)
        logger.error(f"Error, backtrack cycle should not return here: {''.join(tokens)}")
        # would_be_made_rigid = []
        return (cycle_length, False, cycle_length - improper_atoms, bond_cost)

    def play(self, m: Move):

        self._reset_memos()
        addition = ' '
        if m.double_bond and m.ring == 0: # when m.ring != 0, we are closing a ring which started with double bond, (i.e. with TWO sequential moves 'number' + '=', since ring opening cannot be accompanied by doulbeLink), therefore no need to add '=' to the smile.
            addition = '='
            if self.tokens[len(self.tokens) - 1] == '(':
                self.nesting_open_covalence[-2] -= 1
            else:
                self.nesting_open_covalence[-1] -= 1
        if m.triple_bond and m.ring == 0:
            addition = '#'
            if self.tokens[len(self.tokens) - 1] == '(':
                self.nesting_open_covalence[-2] -= 2
            else:
                self.nesting_open_covalence[-1] -= 2
        if m.open_branch:
            addition = '('
            self.nesting_open_covalence[-1] -= 1
            self.nesting_open_covalence.append(1)
            self.nesting_open_atom.append('X')
            if self.open_branch_asap:
                self.open_branch_asap = False
                self.nesting_cycle_to_close.append(self.open_cycles[-1])
            else:
                self.nesting_cycle_to_close.append(0)
        if m.close_branch:
            addition = ')'
            self.nesting_open_covalence.pop()
            self.nesting_open_atom.pop()
            self.nesting_cycle_to_close.pop()
        if m.ring != 0:
            addition = str(m.ring)
            if m.ring in self.open_cycles:
                self.closed_cycles += 1
                self.open_cycles.remove(m.ring)
                for i in range(len(self.nesting_cycle_to_close)):
                    if self.nesting_cycle_to_close[i] == m.ring:
                        self.nesting_cycle_to_close[i] = 0
            else:
                self.open_branch_asap = True
                self.open_cycles.append(m.ring)
            self.nesting_open_covalence[-1] -= 1
            if m.double_bond:
                self.nesting_open_covalence[-1] -= 1
        if m.atom != ' ':
            addition = m.atom
            new_covalence = self.ATOM_COVALENCE.get(m.atom, 0)
            for i in range(len(self.tokens)):
                last_char = self.tokens[-1-i]
                if last_char == '=':
                    new_covalence -= 1
                if last_char == '#':
                    new_covalence -= 2
                else:
                    if last_char != '(':
                        if last_char != ')':
                            break
            self.nesting_open_covalence[-1] = new_covalence
            self.nesting_open_atom[-1] = m.atom
        self.tokens.append(addition)
        if len(self.tokens) > 60: # to be discussed
            self.finish_asap = True
        self.seq.append(m)

    def legal_moves(self) -> list:
        """Legal moves from this state (memoized until the next play()).

        terminal() and the search loops both ask for the move list of the same
        state back to back, and computing it is the expensive part (ring
        back-tracking plus one heuristic() per candidate), so it is computed
        once per state. Returns a fresh list each call so callers may not
        corrupt the memo.
        """
        if self._legal_cache is None:
            self._legal_cache, self._prior_cache = self._compute_legal_moves()
        return list(self._legal_cache)

    def move_log_priors(self) -> list:
        """heuristic() of every legal move, in the order of legal_moves(). Computed
        together with the legal moves (the pruning step already needs them), so a
        playout does not evaluate the n-gram table a second time per move."""
        self.legal_moves()
        if self._prior_cache is None:  # pruning disabled: not computed on the way
            self._prior_cache = [self.heuristic(m) for m in self._legal_cache]
        return list(self._prior_cache)

    def is_complete(self) -> bool:
        """True when the tokens are a finished molecule: no open branch, no open ring and
        no bond symbol waiting for its atom. (A complete state may still have legal
        moves: the molecule can grow until `finish_asap`.)"""
        return len(self.nesting_open_covalence) == 1 and not self.open_cycles and self.tokens[-1] not in ('=', '#')

    def _compute_legal_moves(self) -> tuple:
        """(legal moves, their log priors or None): the rule moves that keep the molecule
        finishable, after the n-gram pruning (rare moves dropped; when no remaining move is
        finishable, every finishable rule move is kept). The pruning is applied first only
        because it is cheaper: the result is the same as pruning the finishable moves."""
        moves, prunable = self._rule_moves()
        if not moves:
            return moves, None
        if not prunable or self.PRUNING_MOVE_TR < 0.0:
            return self._completable(moves), None
        scored = [(mv, self._heuristic_or_none(mv)) for mv in moves]
        # None = no information (unseen n-gram context): dropped, as before. A real
        # 0.0 (probability 1.0) must be kept; the old `heuri != 0.0` test could not
        # tell the two apart.
        kept = [(mv, h) for mv, h in scored if h is not None and math.exp(h) > self.PRUNING_MOVE_TR]
        kept = [(mv, h) for mv, h in kept if self._keeps_finishable(mv)]
        if not kept:  # everything pruned (or the rest is not finishable): every finishable move
            kept = [(mv, h) for mv, h in scored if self._keeps_finishable(mv)]
        if not kept:  # only the finish-mode moves are left (see _finish_moves)
            kept = [(mv, self._heuristic_or_none(mv)) for mv in self._finish_moves()]
        if not kept:  # a finished molecule that cannot grow any more, or (never, tests) a broken invariant
            kept = [] if self.is_complete() else self._broken_invariant(scored)
        return [mv for mv, _ in kept], [0.0 if h is None else h for _, h in kept]  # heuristic()'s "no information" value

    def _keeps_finishable(self, move: Move) -> bool:
        """True if the molecule can still be finished after `move` (see `finishable`)."""
        after = self.clone()
        after.play(move)
        return finishable(after)

    def _finish_moves(self) -> list:
        """The finish-mode rule moves after which the molecule can still be finished. They
        are normal-mode moves too in nearly every state (not in all: with two rings open and the
        inner one at the maximum, normal mode forces its closure, finish mode needs one more free
        valence for it), and should the normal rules ever
        withhold them (e.g. a forced ring closure that cannot be finished), the state being
        finishable guarantees that at least one of them exists: this keeps the generator
        free of dead ends by construction, not only by that property."""
        if self.finish_asap:
            return []
        finish = self.clone()
        finish.finish_asap = True
        return [move for move in finish._rule_moves()[0] if self._keeps_finishable(move)]

    def _completable(self, moves: list) -> list:
        """The moves of `moves` after which the molecule can still be finished."""
        keep = [move for move in moves if self._keeps_finishable(move)]
        if not keep:
            keep = self._finish_moves()
        if not keep:  # a finished molecule that cannot grow any more, or (never, tests) a broken invariant
            keep = [] if self.is_complete() else self._broken_invariant(moves)
        return keep

    def _broken_invariant(self, moves: list) -> list:
        """A state that is neither complete nor has a move that keeps it finishable cannot
        exist (the tests look for one). If it ever did, log it and offer the rule moves
        rather than stop a long run."""
        logger.error(f"No finishable move from {''.join(self.tokens)}; keeping the rule moves")
        return moves

    def _rule_moves(self) -> tuple:
        """(moves allowed by the rules, whether the n-gram pruning applies to them).
        The pruning is skipped for the forced moves (ring closure at the maximum
        length, forced branch opening).

        Seven move categories, generated in this order (so the closing moves come first):
        1. closing a ring
        2. closing a nesting
        3. opening a nesting
        4. adding an atom
        5. adding a double bond
        6. adding a triple bond
        7. opening a ring
        """
        legal_moves = []
        last_char = self.tokens[-1]
        second_last = 'x'
        if len(self.tokens) > 1:
            second_last = self.tokens[-2]
        # checking if there is an open nesting level that could continue afterwards.
        # If there isn't, end with a fluorine, or a double bond and a sulfur or oxygen,
        # while having an open cycle is prohibited.
        could_prevent_cycle_completion = True
        for i in range(len(self.nesting_open_covalence)-1):
            # element in nesting_cycle_to_close = 0 when the cycle is closed (ie when the cycle number shows its second presence in the smile string), this 0 then popped when nesting closed
            if self.nesting_cycle_to_close[len(self.nesting_open_covalence) -1-i] != 0:  # While there is at least one open cycle, there is a possibility that the cycle might be prevented from closing
                break
            if self.nesting_open_covalence[-2-i] != 0: # when the cycle is already closed, if the last open covalence atom has at least one available bond, the molecule has capacity to continue growing
                could_prevent_cycle_completion = False
        can_play_end_cycle = False
        must_close_cycle = False
        ring_at_max = False   # the ring that could be closed now has reached MAX_RING_LEN atoms and cannot grow
        # Legal move 1: ring closure (only possible when at least one ring is open)
        if len(self.open_cycles) >= 1 :
            written_len, _, proper_atoms, bond_cost = self.backtrack_ring(self.tokens, str(self.open_cycles[-1]))
            # size of the ring that closing now would form (the shortest cycle, not the text length)
            cycle_len = self.ring_size(self.open_cycles[-1])
            # bond_cost = valence needed to close the ring
            # if more than one ring is open, we need to make sure the atom at which the current ring is growing has capacity to close current ring + grow previous ring
            if not self.finish_asap or (len(self.open_cycles) == 1 or self.nesting_open_covalence[-1] >= 1 + bond_cost): # nesting_open_covalence[-1] is the atom at which the cycle is growing
                if last_char != '=' and last_char != '#' and not (last_char == '(' and second_last == '=') and not (last_char == '(' and second_last == '#'): # only checking last_char and second_last if last_char != '='
                    # last_char != '=':
                    # "AIzynthfinder forbids "=(", only "(=" is allowed."
                    # "Closing a cycle is prohibited if it blocks everything afterwards."
                    if not (
                        len(self.open_cycles) > 1 and could_prevent_cycle_completion and self.nesting_open_covalence[-1] <= bond_cost
                        ) and (self.nesting_open_covalence[-1] >= 1 + bond_cost - 1):
                        if self.MIN_RING_LEN <= cycle_len <= self.MAX_RING_LEN and proper_atoms >= 4:
                            mv = Move(atom = ' ', double_bond = False, triple_bond=False, open_branch = False, close_branch = False, ring = self.open_cycles[-1], move_type = MoveType.CLOSE_RING)
                            if bond_cost == 2:
                                mv.double_bond = True
                            legal_moves.append(mv)
                            can_play_end_cycle = True
                        if cycle_len >= self.MAX_RING_LEN:
                            must_close_cycle = True
                            ring_at_max = True
                        elif can_play_end_cycle and written_len >= self.MAX_RING_LEN:
                            # C's rule: a ring with MAX_RING_LEN atoms written since its opening digit is closed
                            # at once (its text length, not its size: a ring around a closed inner ring is
                            # smaller than that, so it closes early, e.g. as a 6-ring), when it can be.
                            must_close_cycle = True
            # if below is true, the only legal_move considered is ring closure
            if must_close_cycle and can_play_end_cycle and (not could_prevent_cycle_completion or self.nesting_open_covalence[-1] >= 1 + bond_cost) and self.nesting_open_covalence[-1] >= bond_cost:
                return legal_moves, False
        # A ring that has reached MAX_RING_LEN atoms cannot grow: nothing but its closure (or a
        # branch closure) is allowed while it is open and could not be closed this turn
        # (e.g. right after '='). Other open rings need no such rule: a ring that can no
        # longer be closed within the limit makes the state unfinishable (see `finishable`).
        block_growth = ring_at_max
        # Legal move 2: close a nesting, prohibited when right after a nesting or a double link, or while a cycle is not closed yet
        if len(self.nesting_open_covalence) != 1 and self.nesting_cycle_to_close[-1] == 0 and not self.open_branch_asap:
            if last_char != '=' and last_char != '#' and last_char != '(' and not (could_prevent_cycle_completion and len(self.open_cycles) >0):
                mv = Move(atom = ' ', double_bond = False, triple_bond=False, open_branch = False, close_branch = True, ring = 0, move_type = MoveType.CLOSE_BRANCH)
                legal_moves.append(mv)
        # again: immediate RING closure as nesting closure is not considered as a legal move when self.nesting_cycle_to_close[-1] != 0
        if must_close_cycle and self.nesting_cycle_to_close[-1] != 0:
            return legal_moves, False
        # Legal move 3: open a nesting which is the only legal move when the 'open_branch_asap' flag == True
        # "AIzynthfinder forbids "=(", only "(=" is allowed."
        if self.nesting_open_covalence[-1] >= 1 or last_char == '(':
                # opening of a nesting, prohibited in finish ASAP
            if not block_growth and last_char != '(' and last_char != '#' and last_char != '=' and (not self.finish_asap or (must_close_cycle and not can_play_end_cycle)):
                mv = Move(atom = ' ', double_bond = False, triple_bond=False, open_branch = True, close_branch = False, ring = 0, move_type = MoveType.OPEN_BRANCH)
                legal_moves.append(mv)
            if self.open_branch_asap and (last_char in ATOMS):
                # if open_branch_asap, legal_move only includes open nesting
                mv = Move(atom = ' ', double_bond = False, triple_bond=False, open_branch = True, close_branch = False, ring = 0, move_type = MoveType.OPEN_BRANCH)
                return [mv], False
        # Legal move 4: adding an atom
        if not block_growth and (self.nesting_open_covalence[-1] >= 1 or last_char == '('):
            if not self.finish_asap or last_char in ('=', '#', '(') or len(self.open_cycles) > 0 or (self.open_branch_asap and (last_char not in ATOMS)): # "(self.open_cycles.len() > 0 && !can_play_end_cycle) removed the clause on the end of cycle to avoid having too many forced cycles of size 5."
                for i in self.ATOM_CANDIDATES:
                    atom_type = self.ATOM_MOVE_TYPES.get(i)
                    # conditions for F, L -> Cl, W -> C(F)(F)(F) that would prohibit addition of the three atoms # single valence
                    condition1 = (
                        self.nesting_cycle_to_close[-1] != 0 or # a ring is opened and not closed yet
                        (len(self.open_cycles) > 0 and could_prevent_cycle_completion) or
                        self.open_branch_asap or
                        last_char == '=' or
                        (last_char == '(' and second_last == '=') or
                        last_char == '#' or
                        (last_char == '(' and second_last == '#')
                    )
                    # conditions for O, U -> S(=O)(=O), M -> S(=O) # double valence
                    condition2 = (
                        (self.finish_asap and last_char != '=' and not could_prevent_cycle_completion) or
                        (len(self.open_cycles) > 0 and could_prevent_cycle_completion) or
                        (last_char == '=' and self.nesting_cycle_to_close[-1] != 0) or # ie the atom to be added needs capacity to grow the cycle
                        (last_char == '=' and self.open_branch_asap) or
                         last_char == '#' or
                         (second_last == '#' and last_char == '(') # the atom to be added needs capacity to open nesting
                    )
                    if not ((i in ('F','L','W') and condition1) or (i in ('O','U','M') and condition2)):
                        prev_atom = self.nesting_open_atom[-1] # previous atom that the new atom is to bond to
                        n = 0
                        while prev_atom == 'X': # placeholder atom when nesting opened
                            n += 1
                            prev_atom = self.nesting_open_atom[len(self.nesting_open_covalence) -1-n]
                        bondType = 1
                        if last_char == '=':
                            bondType = 2
                        if last_char == '#':
                            bondType = 3
                        if ((i, prev_atom, bondType) in LEGAL_BONDS) or ((prev_atom, i, bondType) in LEGAL_BONDS) or i == 'U' or i == 'M' or i == 'L' or i == 'W':
                            mv = Move(atom = i, double_bond = False, triple_bond=False, open_branch = False, close_branch = False, ring = 0, move_type = atom_type)
                            legal_moves.append(mv)
        # Legal move 5: adding a double bond
        # Double link and cycle opening are prohibited in finish ASAP."
        if (self.nesting_open_covalence[-1] >= 2 or (last_char == '(' and self.nesting_open_covalence[-2] >= 1)) and not self.finish_asap and not block_growth:
             # Double link is prohibited after a cycle starts.
            if last_char != '=' and last_char != '#':
                mv = Move(atom = ' ', double_bond = True, triple_bond= False, open_branch = False, close_branch = False, ring = 0, move_type = MoveType.ADD_DOUBLE_BOND)
                legal_moves.append(mv)
        # Legal move 6: adding a triple bond
        if (self.nesting_open_covalence[-1] >= 3 or (last_char == '(' and self.nesting_open_covalence[-2] >= 2)) and not self.finish_asap and not block_growth:
        # Triple link is prohibited after a cycle starts.
            if last_char != '=' and last_char != '#':
                mv = Move(atom = ' ', double_bond = False, triple_bond= True, open_branch = False, close_branch = False, ring = 0, move_type = MoveType.ADD_TRIPLE_BOND)
                legal_moves.append(mv)
        # Legal move 7: opening a ring. The free valence it needs is RING_OPEN_MIN_COVALENCE
        # (3 = a carbon with one bond so far); see game/CLAUDE.md for the history of this value.
        # "Opening of a cycle, maximum 9."; since May 29 at most two rings are open at once
        # "to avoid weirdly concatenated rings".
        if self.nesting_open_covalence[-1] >= self.RING_OPEN_MIN_COVALENCE and not self.finish_asap and not block_growth:
            # (a ring bond is single or double: '#' + digit is not supported by the ring bookkeeping)
            if len(self.open_cycles) + self.closed_cycles < 9 and last_char != '(' and last_char != '#' and (last_char not in NUMBERS) and len(self.open_cycles) <= 1:
                mv = Move(atom = ' ', double_bond = False, triple_bond= False, open_branch = False, close_branch = False, ring = len(self.open_cycles) + self.closed_cycles + 1, move_type = MoveType.OPEN_RING)
                legal_moves.append(mv)
        return legal_moves, True

    def to_smiles(self, tokens: Optional[list] = None) -> str:
        """SMILES string of this state's tokens (or of `tokens`), with the shortcut
        letters (U, M, L, W) expanded."""
        if tokens is None:
            if self._smiles_cache is None:
                self._smiles_cache = self.to_smiles(self.tokens)
            return self._smiles_cache
        smile = ""
        for i in tokens:
            if i == 'U':
                smile +='S(=O)(=O)'
            elif i == 'M':
                smile += 'S(=O)'
            elif i == 'L':
                smile += 'Cl'
            elif i == 'W':
                smile += 'C(F)(F)(F)'
            else:
                smile += i
        smile = re.sub(r'\((\d)\)',r'\1',smile) # fixing the (ring_number) pattern
        return smile

    def atom_counts(self) -> tuple:
        """(carbon, nitrogen, oxygen) atom counts of the SMILES built so far,
        expanding the shortcut tokens: U = S(=O)(=O) -> 2 O, M = S(=O) -> 1 O,
        W = C(F)(F)(F) -> 1 C. Single source of truth for the O:C / N:C ratios
        used by lipinskiness() and by run_search's FDA-distribution bins."""
        carbon = nitrogen = oxygen = 0
        for token in self.tokens:
            if token == 'C' or token == 'W':
                carbon += 1
            elif token == 'N':
                nitrogen += 1
            elif token == 'O' or token == 'M':
                oxygen += 1
            elif token == 'U':
                oxygen += 2
        return carbon, nitrogen, oxygen

    def heuristic(self, m: Move) -> float:
        """Log-score of a move; 0.0 when the heuristic has no information."""
        value = self._heuristic_or_none(m)
        return 0.0 if value is None else value

    def _heuristic_or_none(self, m: Move):
        """heuristic() but returning None (not 0.0) when there is no information,
        so legal_moves() can tell "unknown" apart from log(1.0) == 0.0."""

        mv = 'a'
        if m.double_bond:
            mv = '='
        if m.open_branch:
            mv = '('
        if m.close_branch:
            mv = ')'
        if m.ring !=0:
            mv = 'X'
        if m.atom != ' ':
            mv = m.atom
        if m.triple_bond:
            mv = '#'
        s = ""
        if mv == 'X' and (m.ring in self.open_cycles):
            (si, _, _, _) = self.backtrack_ring(self.tokens, str(m.ring))
            log_prob = self.RING_SIZE_LOG_PROBS.get(si)
            if log_prob is not None:
                return log_prob
        for i in range(self.NGRAM_LEN):
            if len(self.tokens) > self.NGRAM_LEN - i - 1:
                if self.tokens[-(self.NGRAM_LEN-i)] in NUMBERS:
                    s += 'X'
                else:
                    s += self.tokens[-(self.NGRAM_LEN-i)]
        key = self.NGRAMS.get(s)
        if key is None:
            return None
        ret = key.get(mv)
        if ret is None:
            # The context s WAS seen in training, but mv never followed
            # it there - that's evidence against the move, not an
            # absence of information, so penalize it strongly instead
            # of returning the same neutral 0.0 used for an unseen
            # context (see GameConfig.unobserved_move_log_score).
            return self.UNOBSERVED_MOVE_LOG_SCORE
        return math.log(ret)


# --------------------------------------------------------------- finishability
# `State` only offers moves after which the molecule can still be finished. "Finished" =
# `is_complete()`; "can be finished" = some sequence of FINISH-MODE moves (the moves
# available once `finish_asap` is set: no new branch, ring, double or triple bond; atoms
# only where a ring or bond has to be completed) leads to a complete state. Finish mode
# is what the game falls back to after 60 tokens, so every state the generator reaches
# can be closed whenever the token budget runs out, and a state without legal moves is a
# complete molecule. Finish mode only restricts normal mode (checked by the tests), so
# a finishable state always keeps at least one legal move until it is complete.
#
# The search below is exact (it runs the real rules, not a model of them) and short: finish
# mode only closes things, so a completion has a few tokens (a ring needs at most
# MAX_RING_LEN atoms). It stays finite because a ring that can no longer be closed within
# MAX_RING_LEN atoms ends the branch at once (`State.ring_unclosable`); without that, a ring
# that has outgrown the limit would be extended for ever. Results are memoized per token sequence and ring-size limits (the
# rules are a function of them).

FINISH_DEPTH_LIMIT = 120          # tokens a completion may add; never reached, see the tests
_FINISHABLE: dict = {}            # tuple(tokens) -> bool
_FINISHABLE_MAX_ENTRIES = 50_000    # ~1 KB per entry: tens of MB per process at most; the memo only helps within a playout


def finishable(state: State, depth: int = 0, shortcut: bool = True) -> bool:
    """True if `state` can be completed using finish-mode moves only. `state` is a
    throw-away copy: it is switched to finish mode and the search plays on clones.
    `shortcut=False` turns the ring-free fast path off (tests only: the memo is then
    bypassed too, so the two answers can be compared)."""
    state.finish_asap = True
    if state.is_complete():
        return True
    if shortcut and not state.open_cycles and state.tokens[-1] not in ('=', '#', '('):
        # Only branches are open and the last token is an atom, a ring digit or ')':
        # closing the branches one by one is always legal (the rules only hold a branch
        # back while a ring is open or a bond is pending). Same answer as the search
        # below; the tests compare the two (`finishable(..., shortcut=False)`).
        return True
    key = (state.MIN_RING_LEN, state.MAX_RING_LEN, state._finish_key())
    known = _FINISHABLE.get(key) if shortcut else None
    if known is not None:
        return known
    if state.open_cycles and state.ring_unclosable():
        result = False   # an open ring can no longer be closed within MAX_RING_LEN atoms
    elif depth >= FINISH_DEPTH_LIMIT:
        logger.error(f"finishable(): depth limit reached at {''.join(state.tokens)}")
        return False
    else:
        result = False
        for move in state._rule_moves()[0]:
            after = state.clone()
            after.play(move)
            if finishable(after, depth + 1, shortcut):
                result = True
                break
    if shortcut:
        if len(_FINISHABLE) >= _FINISHABLE_MAX_ENTRIES:
            _FINISHABLE.clear()
        _FINISHABLE[key] = result
    return result
