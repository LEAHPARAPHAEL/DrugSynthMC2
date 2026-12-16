"""The molecule-building game: a SMILES is grown one token at a time.

`State` holds the molecule under construction and produces its legal moves. They come from
three layers (the design choices and constraints of the rules: game/CLAUDE.md):

1. rules (`State._rule_moves`): what valence, syntax, the bond table, ring sizes and the ring and
   branch bookkeeping allow here. One method per move category, in `RULE_ORDER`;
2. finishability (`finishable`): of those, only the moves after which the molecule can still be
   FINISHED are offered, so the game never ends in a dead end;
3. n-gram pruning of rare moves (never empties the list).
"""

import json
import logging
import math
import re

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from game import rings
from game.rules import (ATOM_CANDIDATES, ATOM_COUNTS, ATOM_COVALENCE, ATOM_SET, NUMBER_SET, NUMBERS, OXO_ATOMS,
                        SHORTCUTS, TERMINAL_ATOMS, bond_allowed)
from settings.config import GameConfig

logger = logging.getLogger(__name__)

_BOND_ORDER = {'=': 2, '#': 3}               # bond symbol -> order
_EXTRA_ORDER = {'=': 1, '#': 2}              # valence a bond symbol takes besides the single bond
_ABSTRACT_TOKENS = str.maketrans({atom: 'a' for atom in ATOM_SET})   # see State._finish_key


# ------------------------------------------------------------------------------ settings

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
    State.apply_game_settings(config.game)
    State.NGRAMS = load_ngrams(config.ngrams_path())


# ------------------------------------------------------------------------------ moves

class MoveType(IntEnum):
    """Move-type code stored on Move.move_type (also indexes the NRPA policy)."""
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


_ATOM_MOVE_TYPES = {
    'C': MoveType.ADD_ATOM_C, 'O': MoveType.ADD_ATOM_O, 'N': MoveType.ADD_ATOM_N, 'F': MoveType.ADD_ATOM_F,
    'S': MoveType.ADD_ATOM_S, 'P': MoveType.ADD_ATOM_P, 'U': MoveType.ADD_ATOM_U, 'M': MoveType.ADD_ATOM_M,
    'L': MoveType.ADD_ATOM_L, 'W': MoveType.ADD_ATOM_W,
}


@dataclass(eq=True)
class Move:
    """A single legal move, one token. Exactly one of: `atom` (an atom letter; ' ' = none),
    `double_bond` / `triple_bond` (a bond symbol), `open_branch` / `close_branch`, `ring` (a
    ring digit: opens the ring, or closes it if it is open; `double_bond` then says the ring
    bond is double). move_type is a MoveType code. Moves are never changed after creation and
    the generator hands out shared instances."""

    atom: str
    double_bond: bool
    triple_bond: bool
    open_branch: bool
    close_branch: bool
    ring: int

    move_type: Optional[int] = field(default=None, compare=False)
    # The character the n-gram table knows this move by: the token, with every ring digit as 'X'
    # and any atom-free, bond-free move as 'a' (derived, see __post_init__).
    ngram_symbol: str = field(default='', compare=False, repr=False)

    def __post_init__(self):
        symbol = 'a'
        if self.double_bond:
            symbol = '='
        if self.open_branch:
            symbol = '('
        if self.close_branch:
            symbol = ')'
        if self.ring != 0:
            symbol = 'X'
        if self.atom != ' ':
            symbol = self.atom
        if self.triple_bond:
            symbol = '#'
        self.ngram_symbol = symbol

    def __hash__(self):
        return hash((self.atom, self.double_bond, self.triple_bond, self.open_branch, self.close_branch, self.ring))


def _move(move_type, atom=' ', double_bond=False, triple_bond=False, open_branch=False, close_branch=False, ring=0):
    return Move(atom=atom, double_bond=double_bond, triple_bond=triple_bond, open_branch=open_branch,
                close_branch=close_branch, ring=ring, move_type=move_type)


# The moves that do not depend on the state are created once.
_OPEN_BRANCH = _move(MoveType.OPEN_BRANCH, open_branch=True)
_CLOSE_BRANCH = _move(MoveType.CLOSE_BRANCH, close_branch=True)
_DOUBLE_BOND = _move(MoveType.ADD_DOUBLE_BOND, double_bond=True)
_TRIPLE_BOND = _move(MoveType.ADD_TRIPLE_BOND, triple_bond=True)
_ATOM_MOVES = tuple((atom, _move(_ATOM_MOVE_TYPES[atom], atom=atom)) for atom in ATOM_CANDIDATES)
_RING_MOVES: dict = {}                       # (ring, kind) -> Move, kind 'open' / 'close' / 'close double'


def _ring_move(ring: int, kind: str) -> Move:
    move = _RING_MOVES.get((ring, kind))
    if move is None:
        move = _RING_MOVES[(ring, kind)] = _move(
            MoveType.OPEN_RING if kind == 'open' else MoveType.CLOSE_RING, ring=ring, double_bond=(kind == 'close double'))
    return move


class _Situation:
    """What the rules ask about the current position, read from the state once per call of
    `State._rule_moves`. Free valence = what the atom the next token attaches to can still bond."""
    __slots__ = ('last', 'pending', 'free', 'spare', 'n_open', 'ring_branch', 'outer_full', 'asap')

    def __init__(self, state: "State"):
        tokens, valence, ring_of_level = state.tokens, state.nesting_open_covalence, state.nesting_cycle_to_close
        last = self.last = tokens[-1]
        self.pending = last if last in _BOND_ORDER else ''       # bond symbol waiting for its atom
        self.free = valence[-1]
        # valence the next bond may still be raised by (a double bond needs 1, a triple bond 2):
        # right after '(' the bond to the branch is already paid and the parent pays the rest
        self.spare = valence[-2] if last == '(' else valence[-1] - 1
        self.n_open = len(state.open_cycles)
        self.ring_branch = ring_of_level[-1] != 0                # this branch is the one forced by an open ring
        self.asap = state.open_branch_asap                       # a ring was just opened: its branch comes next
        # No atom outside the current branch (up to the branch forced by an open ring) has free valence
        # left, so once this branch is closed nothing can grow any more.
        outer_full = True
        for level in range(len(valence) - 1, 0, -1):
            if ring_of_level[level] != 0:
                break
            if valence[level - 1] != 0:
                outer_full = False
                break
        self.outer_full = outer_full


# ------------------------------------------------------------------------------ state

class State:
    """The molecule under construction (see the module docstring and game/CLAUDE.md).

    Data: `tokens` (starts ['C']), `seq` (moves played), and per open branch level (`(` opens one)
    three parallel lists: `nesting_open_atom` (the atom the next bond is checked against; 'X' before
    the first atom of a branch), `nesting_open_covalence` (its free valence) and
    `nesting_cycle_to_close` (the ring whose closure this branch is forced to wait for, 0 = none);
    `open_cycles` (ring digits opened, not yet closed, innermost last), `closed_cycles`,
    `open_branch_asap` (a ring was just opened: a branch must follow its first atom) and
    `finish_asap` (finish mode: the token budget is spent, only moves that complete the molecule)."""

    # Ring-size preference used by heuristic() when closing a ring; values
    # are log-probabilities derived from this model's own closure stats.
    RING_SIZE_LOG_PROBS = {
        5: math.log(0.595046 / (0.595046 + 1.958514 + 0.053870)),
        6: math.log(1.958514 / (1.958514 + 0.053870)),
        7: math.log(1.0),
    }
    ATOM_COVALENCE: dict = ATOM_COVALENCE
    # Game settings: the GameConfig defaults until configure() installs those of the run.
    NGRAMS: dict = {}
    NGRAM_LEN: int = GameConfig.ngram_len
    PRUNING_MOVE_TR: float = GameConfig.pruning_move_tr
    MIN_RING_LEN: int = GameConfig.min_ring_len
    MAX_RING_LEN: int = GameConfig.max_ring_len
    UNOBSERVED_MOVE_LOG_SCORE: float = GameConfig.unobserved_move_log_score
    MAX_TOKENS: int = GameConfig.max_tokens
    RING_OPEN_MIN_VALENCE: int = GameConfig.ring_open_min_valence
    MAX_OPEN_RINGS: int = GameConfig.max_open_rings
    SHORTCUTS_USE_BOND_TABLE: bool = GameConfig.shortcuts_use_bond_table

    @classmethod
    def apply_game_settings(cls, game: GameConfig):
        """Install the rule parameters of a GameConfig (everything but the n-gram table)."""
        cls.NGRAM_LEN = game.ngram_len
        cls.PRUNING_MOVE_TR = game.pruning_move_tr
        cls.MIN_RING_LEN = game.min_ring_len
        cls.MAX_RING_LEN = game.max_ring_len
        cls.UNOBSERVED_MOVE_LOG_SCORE = game.unobserved_move_log_score
        cls.MAX_TOKENS = game.max_tokens
        cls.RING_OPEN_MIN_VALENCE = game.ring_open_min_valence
        cls.MAX_OPEN_RINGS = game.max_open_rings
        cls.SHORTCUTS_USE_BOND_TABLE = game.shortcuts_use_bond_table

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
        self._graph_cache = rings.ring_graph(self.tokens)

    def _reset_memos(self):
        self._legal_cache = None   # legal moves
        self._prior_cache = None   # heuristic log-score of each legal move, same order
        self._smiles_cache = None
        self._graph_cache = None   # molecular graph of the tokens (rings.ring_graph); play() extends it, see there
        self._ring_cache = {}      # (ring digit, max ring length) -> (text stats, shortest-cycle size) of closing it now
        self._ngram_row = False    # the n-gram table row of the current context (None = unseen, False = not looked up yet)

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
        state["_ring_cache"] = {}
        state["_ngram_row"] = False
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._graph_cache = rings.ring_graph(self.tokens)

    # ------------------------------------------------------------------ bookkeeping: play

    def play(self, m: Move):
        """Append the token of move `m` and update the bookkeeping lists (mutates; callers clone first)."""
        graph = self._graph_cache
        self._reset_memos()
        if m.atom != ' ':
            token = self._play_atom(m.atom)
        elif m.ring != 0:
            token = self._play_ring(m)
        elif m.open_branch:
            token = self._play_open_branch()
        elif m.close_branch:
            token = ')'
            self.nesting_open_covalence.pop()
            self.nesting_open_atom.pop()
            self.nesting_cycle_to_close.pop()
        elif m.double_bond or m.triple_bond:
            token = '=' if m.double_bond else '#'
            # right after '(' the branch bond is paid by the parent atom, which pays the extra order too
            level = -2 if self.tokens[-1] == '(' else -1
            self.nesting_open_covalence[level] -= _EXTRA_ORDER[token]
        else:
            token = ' '   # an empty move: nothing is written (never generated)
        self.tokens.append(token)
        self._graph_cache = rings.extend_graph(graph, token) if graph is not None else None
        if len(self.tokens) > self.MAX_TOKENS:
            self.finish_asap = True
        self.seq.append(m)

    def _play_atom(self, atom: str) -> str:
        # The valence the new atom keeps: its own, less what the bond symbol written before it takes.
        # (A bond symbol is at most the last token, or the last before a '(' that closes onto it.)
        self.nesting_open_covalence[-1] = self.ATOM_COVALENCE.get(atom, 0) - _EXTRA_ORDER.get(self.tokens[-1], 0)
        self.nesting_open_atom[-1] = atom
        return atom

    def _play_ring(self, m: Move) -> str:
        ring = m.ring
        if ring in self.open_cycles:       # closing: the branch that waited for it is free again
            self.closed_cycles += 1
            self.open_cycles.remove(ring)
            for i, waiting in enumerate(self.nesting_cycle_to_close):
                if waiting == ring:
                    self.nesting_cycle_to_close[i] = 0
        else:                              # opening: a branch must follow the next atom
            self.open_branch_asap = True
            self.open_cycles.append(ring)
        self.nesting_open_covalence[-1] -= 2 if m.double_bond else 1
        return str(ring)

    def _play_open_branch(self) -> str:
        self.nesting_open_covalence[-1] -= 1
        self.nesting_open_covalence.append(1)
        self.nesting_open_atom.append('X')   # no atom yet: bonds are checked against the one before
        if self.open_branch_asap:            # the branch forced by the ring just opened
            self.open_branch_asap = False
            self.nesting_cycle_to_close.append(self.open_cycles[-1])
        else:
            self.nesting_cycle_to_close.append(0)
        return '('

    # ------------------------------------------------------------------ queries

    def terminal(self) -> bool:
        return len(self.legal_moves()) == 0

    def is_complete(self) -> bool:
        """True when the tokens are a finished molecule: no open branch, no open ring and
        no bond symbol waiting for its atom. (A complete state may still have legal
        moves: the molecule can grow until `finish_asap`.)"""
        return len(self.nesting_open_covalence) == 1 and not self.open_cycles and self.tokens[-1] not in _BOND_ORDER

    def to_smiles(self, tokens: Optional[list] = None) -> str:
        """SMILES string of this state's tokens (or of `tokens`), with the shortcut
        letters (U, M, L, W) expanded."""
        if tokens is None:
            if self._smiles_cache is None:
                self._smiles_cache = self.to_smiles(self.tokens)
            return self._smiles_cache
        smile = ''.join([SHORTCUTS.get(token, token) for token in tokens])
        return re.sub(r'\((\d)\)', r'\1', smile)  # fixing the (ring_number) pattern

    def atom_counts(self) -> tuple:
        """(carbon, nitrogen, oxygen) atom counts of the SMILES built so far, expanding the
        shortcut tokens (rules.ATOM_COUNTS). Single source of truth for the O:C / N:C ratios
        used by lipinskiness() and by run_search's FDA-distribution bins."""
        carbon = nitrogen = oxygen = 0
        for token in self.tokens:
            counts = ATOM_COUNTS.get(token)
            if counts is not None:
                carbon += counts[0]
                nitrogen += counts[1]
                oxygen += counts[2]
        return carbon, nitrogen, oxygen

    # ------------------------------------------------------------------ rings

    def _ring_graph(self) -> tuple:
        """rings.ring_graph of the tokens, memoized per state."""
        if self._graph_cache is None:
            self._graph_cache = rings.ring_graph(self.tokens)
        return self._graph_cache

    def ring_text_stats(self, ring) -> tuple:
        """(written_len, proper_atoms, bond_cost) of the open ring `ring` (rings.ring_text_stats)."""
        return self._ring_info(ring)[0]

    def ring_size(self, ring) -> int:
        """Size of the ring that closing `ring` (an open ring digit) at the current atom would
        form: the shortest cycle through the new bond, measured on the molecular graph. (Not
        the number of atoms written since the digit: an inner ring that is already closed is
        a shortcut, so a fused ring is smaller than the text between its digits.)"""
        adjacency, current, _, openers = self._ring_graph()
        distance = rings.distances(adjacency, openers[str(ring)]).get(current)
        return 10 ** 6 if distance is None else distance + 1

    def _ring_info(self, ring) -> tuple:
        """((written_len, proper_atoms, bond_cost), size) of closing `ring` now, memoized per state.
        The size is only searched up to MAX_RING_LEN (larger rings count as 10**6: the rules
        only ask whether the size is within the limits or has reached the maximum)."""
        info = self._ring_cache.get((ring, self.MAX_RING_LEN))
        if info is None:
            adjacency, current, _, openers = self._ring_graph()
            distance = rings.distances(adjacency, openers[str(ring)], limit=self.MAX_RING_LEN - 1).get(current)
            size = 10 ** 6 if distance is None else distance + 1
            info = self._ring_cache[(ring, self.MAX_RING_LEN)] = (rings.ring_text_stats(self.tokens, str(ring)), size)
        return info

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
            attach = [current, *parents[marked:]]
            later = [openers[str(r)] for r in self.open_cycles[i + 1:]]
            distance = rings.distances(adjacency, openers[str(ring)], (attach + later) if later else None,
                                       limit=self.MAX_RING_LEN - 1)
            near = [distance[a] for a in attach if a in distance]
            far = [distance[a] for a in later if a in distance]
            if not ((near and min(near) + 1 <= self.MAX_RING_LEN) or (far and min(far) + 2 <= self.MAX_RING_LEN)):
                return True
        return False

    # ------------------------------------------------------------------ layer 1: the rules

    # The move categories, in the order their moves are listed. Closing moves come first; a
    # category may be forced (it then is the only move offered and escapes the n-gram pruning).
    RULE_ORDER = ('ring closure', 'branch closure', 'branch opening', 'atoms', 'double bond', 'triple bond',
                  'ring opening')

    def _rule_moves(self) -> tuple:
        """(moves allowed by the rules, whether the n-gram pruning applies to them). The pruning is
        skipped for the forced moves: closing a ring that has reached its length, the branch that
        must follow a ring opening.

        A ring that has reached MAX_RING_LEN atoms cannot grow: nothing but its closure (or a branch
        closure) is allowed while it is open and could not be closed this turn (e.g. right after
        '='). Other open rings need no such rule: a ring that can no longer be closed within the
        limit makes the state unfinishable (see `finishable`)."""
        s = _Situation(self)
        closing, cost, must_close, ring_at_max = self._ring_closure(s)
        # A ring that has to be closed now and can be: that is the only move.
        if must_close and closing is not None and (not s.outer_full or s.free >= 1 + cost):
            return [closing], False
        moves = [closing] if closing is not None else []
        if self._may_close_branch(s):
            moves.append(_CLOSE_BRANCH)
        if must_close and s.ring_branch:    # a ring must close but cannot yet, and this branch is waiting for it
            return moves, False
        if s.asap and s.last in ATOM_SET and s.free >= 1:
            return [_OPEN_BRANCH], False   # the branch that must follow the first atom of a ring
        if ring_at_max:
            return moves, True
        if self._may_open_branch(s, closing is not None, must_close):
            moves.append(_OPEN_BRANCH)
        if s.free >= 1:
            moves.extend(self._atom_moves(s))
        if not self.finish_asap and not s.pending:
            if s.spare >= 1:
                moves.append(_DOUBLE_BOND)
            if s.spare >= 2:
                moves.append(_TRIPLE_BOND)
        if self._may_open_ring(s):
            moves.append(_ring_move(s.n_open + self.closed_cycles + 1, 'open'))
        return moves, True

    def _ring_closure(self, s: _Situation) -> tuple:
        """(closing move or None, its valence cost, must close, ring at maximum) for the ring that
        could be closed now (the innermost open one).

        Closing needs: a free valence for the ring bond (and, with several rings open, for growing
        the outer one afterwards), no bond symbol pending (AiZynthFinder forbids `=(`), a cycle of
        MIN_RING_LEN..MAX_RING_LEN atoms measured on the molecule, and as many atoms outside inner
        rings as the minimum ring needs (C's `proper_atoms` rule). `must close`: the ring has reached
        MAX_RING_LEN atoms, or (C's forced closure) MAX_RING_LEN atoms were written since its opening
        digit and closing is legal; the first also sets `ring at maximum`: it cannot grow any more."""
        if not s.n_open:
            return None, 1, False, False
        ring = self.open_cycles[-1]
        (written_len, proper_atoms, cost), size = self._ring_info(ring)
        if self.finish_asap and s.n_open > 1 and s.free < 1 + cost:
            return None, cost, False, False
        if s.pending:
            return None, cost, False, False
        # "Closing a cycle is prohibited if it blocks everything afterwards": with several rings open
        # and nothing outside to grow from, the atom must keep a valence beyond the bond.
        if s.free < cost or (s.n_open > 1 and s.outer_full and s.free <= cost):
            return None, cost, False, False
        closing = None
        if self.MIN_RING_LEN <= size <= self.MAX_RING_LEN and proper_atoms >= self.MIN_RING_LEN - 1:
            closing = _ring_move(ring, 'close double' if cost == 2 else 'close')
        if size >= self.MAX_RING_LEN:
            return closing, cost, True, True
        return closing, cost, closing is not None and written_len >= self.MAX_RING_LEN, False

    def _may_close_branch(self, s: _Situation) -> bool:
        """A branch is closed only when it is not the one waiting for a ring, no ring was just
        opened, no bond symbol or '(' is the last token, and (with a ring open) something outside
        can still grow."""
        return (len(self.nesting_open_covalence) != 1 and not s.ring_branch and not s.asap
                and s.last not in '=#(' and not (s.outer_full and s.n_open > 0))

    def _may_open_branch(self, s: _Situation, can_close_ring: bool, must_close: bool) -> bool:
        """A branch opens on an atom that still has a valence, not after a bond symbol or '('
        (AiZynthFinder forbids `=(`), and not in finish mode unless a ring has to close and cannot."""
        return (s.free >= 1 and not s.pending and s.last != '('
                and (not self.finish_asap or (must_close and not can_close_ring)))

    def _atom_moves(self, s: _Situation) -> list:
        """The atoms that may be added: one per entry of rules.ATOM_CANDIDATES, in that order.

        Finish mode adds atoms only where something has to be completed: after a bond symbol or
        '(', while a ring is open, or right after a ring was opened. Then, per atom:
        * valence: F, Cl, CF3 (TERMINAL_ATOMS) take no bond symbol (they have one valence);
          O, U, M (OXO_ATOMS) no triple bond;
        * the molecule has to go on: terminal atoms are not put where the chain must continue
          (the branch forced by a ring, a ring whose outer atoms are all full, right after a ring
          was opened), nor O, U, M after `=` there, nor O, U, M where a ring is open and nothing
          outside can grow, nor O, U, M in finish mode when something outside can still grow;
        * the bond table (rules.bond_allowed) against the atom it attaches to."""
        last = s.last
        if self.finish_asap and not (s.pending or last == '(' or s.n_open or (s.asap and last not in ATOM_SET)):
            return []
        dangling_open = s.n_open > 0 and s.outer_full      # an open ring with nothing outside to grow from
        no_terminal = s.ring_branch or dangling_open or s.asap or bool(s.pending)
        no_oxo = ((self.finish_asap and last != '=' and not s.outer_full) or dangling_open
                  or (last == '=' and (s.ring_branch or s.asap)) or last == '#')
        anchor = self._bond_anchor()
        order = _BOND_ORDER.get(last, 1)
        use_table = self.SHORTCUTS_USE_BOND_TABLE
        return [move for atom, move in _ATOM_MOVES
                if not (no_terminal and atom in TERMINAL_ATOMS) and not (no_oxo and atom in OXO_ATOMS)
                and bond_allowed(atom, anchor, order, use_table)]

    def _bond_anchor(self) -> str:
        """The atom a new atom bonds to: the nearest one on the branch stack ('X' = no atom written yet in this branch)."""
        level = len(self.nesting_open_atom) - 1
        while self.nesting_open_atom[level] == 'X':
            level -= 1
        return self.nesting_open_atom[level]

    def _may_open_ring(self, s: _Situation) -> bool:
        """A ring opens (free valence RING_OPEN_MIN_VALENCE needed: with 3, only on a carbon that so
        far has one bond; see game/CLAUDE.md) outside finish mode, not after '(' or '#' (the ring
        bookkeeping knows single and double ring bonds only) nor another ring digit, with at most
        MAX_OPEN_RINGS open at once ("to avoid weirdly concatenated rings") and the nine labels
        not used up."""
        return (not self.finish_asap and s.free >= self.RING_OPEN_MIN_VALENCE and s.last not in '(#'
                and s.last not in NUMBER_SET and s.n_open < self.MAX_OPEN_RINGS
                and s.n_open + self.closed_cycles < len(NUMBERS))

    # ------------------------------------------------------------------ legal moves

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

    def policy_codes(self, moves) -> list:
        """(global, coarse, full, shape) table keys of every move, for GNRPA's adaptive policy (search/policy.py): the move type
        alone, with the last token, with the n-gram context (the last NGRAM_LEN tokens, ring digits as 'X'), with the
        length of the molecule so far (tokens, buckets of 10)."""
        last = self.tokens[-1] if self.tokens else ''
        last = 'X' if last in NUMBER_SET else last
        context = ''.join(['X' if t in NUMBER_SET else t for t in self.tokens[-self.NGRAM_LEN:]])
        size = min(len(self.tokens) // 10, 6)
        return [((m.move_type,), (m.move_type, last), (m.move_type, context), (m.move_type, size)) for m in moves]

    def move_log_priors(self) -> list:
        """heuristic() of every legal move, in the order of legal_moves(). Computed
        together with the legal moves (the pruning step already needs them), so a
        playout does not evaluate the n-gram table a second time per move."""
        self.legal_moves()
        if self._prior_cache is None:  # pruning disabled: not computed on the way
            self._prior_cache = [self.heuristic(m) for m in self._legal_cache]
        return list(self._prior_cache)

    def _compute_legal_moves(self) -> tuple:
        """(legal moves, their log priors or None): the rule moves that keep the molecule
        finishable, after the n-gram pruning (rare moves dropped; when no remaining move is
        finishable, every finishable rule move is kept). The pruning is applied first only
        because it is cheaper: the result is the same as pruning the finishable moves."""
        candidates, prunable = self._rule_moves()
        if not candidates:
            return candidates, None
        pruning = prunable and self.PRUNING_MOVE_TR >= 0.0
        if pruning:
            # None = no information (unseen n-gram context): dropped. A real 0.0 (probability 1.0) is kept.
            priors = [(m, self._prior(m)) for m in candidates]
            likely = [m for m, p in priors if p is not None and math.exp(p) > self.PRUNING_MOVE_TR]
            likely_ids = {id(m) for m in likely}
            stages = (likely, [m for m in candidates if id(m) not in likely_ids])
        else:
            stages = (candidates,)
        kept = []
        for stage in stages:   # the likely moves that can be finished; failing that, any move that can
            kept = [m for m in stage if self._keeps_finishable(m)]
            if kept:
                break
        if not kept:           # only the finish-mode moves are left (see _finish_moves)
            kept = self._finish_moves()
        if not kept and not self.is_complete():   # (a finished molecule that cannot grow any more has no move)
            kept = self._broken_invariant(candidates)
        return kept, ([self.heuristic(m) for m in kept] if pruning else None)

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

    def _broken_invariant(self, moves: list) -> list:
        """A state that is neither complete nor has a move that keeps it finishable cannot
        exist (the tests look for one). If it ever did, log it and offer the rule moves
        rather than stop a long run."""
        logger.error(f"No finishable move from {''.join(self.tokens)}; keeping the rule moves")
        return moves

    # ------------------------------------------------------------------ layer 3: the n-gram heuristic

    def heuristic(self, m: Move) -> float:
        """Log-score of a move; 0.0 when the heuristic has no information."""
        value = self._prior(m)
        return 0.0 if value is None else value

    def _prior(self, m: Move):
        """heuristic() but None (not 0.0) when there is no information, so legal_moves() can tell
        "unknown" apart from log(1.0) == 0.0: closing a ring is scored by the text length of the
        ring (RING_SIZE_LOG_PROBS), every other move by the n-gram table: None for an unseen
        context, UNOBSERVED_MOVE_LOG_SCORE for a seen context the move never followed (evidence
        against the move, not an absence of information; see GameConfig.unobserved_move_log_score)."""
        if m.ring != 0 and m.ring in self.open_cycles:
            log_prob = self.RING_SIZE_LOG_PROBS.get(self.ring_text_stats(m.ring)[0])
            if log_prob is not None:
                return log_prob
        row = self._ngram_context_row()
        if row is None:
            return None
        probability = row.get(m.ngram_symbol)
        return self.UNOBSERVED_MOVE_LOG_SCORE if probability is None else math.log(probability)

    def _ngram_context_row(self):
        """The n-gram table row {next move: probability} for the last NGRAM_LEN tokens (ring digits
        as 'X'), None if the table has not seen this context. Memoized per state."""
        if self._ngram_row is False:
            context = ''.join(['X' if t in NUMBER_SET else t for t in self.tokens[-self.NGRAM_LEN:]])
            self._ngram_row = self.NGRAMS.get(context)
        return self._ngram_row

    # ------------------------------------------------------------------ layer 2: finishability

    def _finish_key(self) -> tuple:
        """Everything the finish-mode rules read, and nothing else: the tokens with each atom letter
        replaced by `a` (the rules, the ring text and the ring graph only count atoms), plus the
        bookkeeping lists, which hold the atom that matters at each open branch level (the one the
        next bond is checked against) and the free valences. Two states with the same key have the
        same finish-mode moves, now and after any sequence of moves, so they are finishable or not
        together; the many orders in which a ring body can be filled with different atoms collapse
        into a few keys. The tests compare the memoized answer with the plain search."""
        return (''.join(self.tokens).translate(_ABSTRACT_TOKENS), tuple(self.nesting_open_atom),
                tuple(self.nesting_open_covalence), tuple(self.nesting_cycle_to_close),
                tuple(self.open_cycles), self.closed_cycles, self.open_branch_asap)

    def _rules_key(self) -> tuple:
        """The settings the finish-mode rules depend on (part of the finishability memo key)."""
        return (self.MIN_RING_LEN, self.MAX_RING_LEN, self.SHORTCUTS_USE_BOND_TABLE)


# --------------------------------------------------------------- finishability
# `State` only offers moves after which the molecule can still be finished. "Finished" =
# `is_complete()`; "can be finished" = some sequence of FINISH-MODE moves (the moves
# available once `finish_asap` is set: no new branch, ring, double or triple bond; atoms
# only where a ring or bond has to be completed) leads to a complete state. Finish mode
# is what the game falls back to once the token budget (`game.max_tokens`) is spent, so every
# state the generator reaches can be closed whenever the budget runs out, and a state without
# legal moves is a complete molecule.
#
# The search below is exact (it runs the real rules, not a model of them) and short: finish
# mode only closes things, so a completion has a few tokens (a ring needs at most
# MAX_RING_LEN atoms). It stays finite because a ring that can no longer be closed within
# MAX_RING_LEN atoms ends the branch at once (`State.ring_unclosable`); without that, a ring
# that has outgrown the limit would be extended for ever. Results are memoized per abstract state
# (`State._finish_key`) and rule settings.

FINISH_DEPTH_LIMIT = 120          # tokens a completion may add; never reached, see the tests
_FINISHABLE: dict = {}            # (rule settings, State._finish_key) -> bool
_FINISHABLE_MAX_ENTRIES = 50_000    # ~1 KB per entry: tens of MB per process at most; the memo only helps within a playout


def finishable(state: State, depth: int = 0, shortcut: bool = True) -> bool:
    """True if `state` can be completed using finish-mode moves only. `state` is a
    throw-away copy: it is switched to finish mode and the search plays on clones.
    `shortcut=False` turns the fast paths and the memo off (tests only), so the two answers
    can be compared."""
    state.finish_asap = True
    if state.is_complete():
        return True
    if shortcut and not state.open_cycles and state.tokens[-1] not in ('=', '#', '('):
        # Only branches are open and the last token is an atom, a ring digit or ')':
        # closing the branches one by one is always legal (the rules only hold a branch
        # back while a ring is open or a bond is pending). Same answer as the search
        # below; the tests compare the two (`finishable(..., shortcut=False)`).
        return True
    key = (state._rules_key(), state._finish_key())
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
