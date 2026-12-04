import json
import logging
import math
import re

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from dsmc.constants import (
    ATOM_COVALENCE,
    ATOMS,
    LEGAL_BONDS,
    MAX_RING_LEN,
    MIN_RING_LEN,
    NGRAM_LEN,
    NGRAM_UNOBSERVED_MOVE_LOG_SCORE,
    NUMBERS,
    PRUNING_MOVE_TR,
)

logger = logging.getLogger(__name__)

# S(=O)(=O) -> U
# S(=O) -> M
# Cl -> L
# C(F)(F)(F) -> W

ngrams_path = "ngrams/ngram_db_app_inv.json"

with open(ngrams_path, 'r') as f:
    ngrams = json.load(f)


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
    """play()/legal_moves()/heuristic() and the rest of the move-generation
    algorithm for the cyanide SMILES vocabulary.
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
    NGRAMS: dict = ngrams
    NGRAM_LEN: int = NGRAM_LEN
    PRUNING_MOVE_TR: float = PRUNING_MOVE_TR
    MIN_RING_LEN: int = MIN_RING_LEN
    MAX_RING_LEN: int = MAX_RING_LEN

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
        for name in ("_legal_cache", "_prior_cache", "_smiles_cache"):
            state[name] = None
        return state

    def terminal(self) -> bool:

        return len(self.legal_moves()) == 0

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
        s = ""
        for c in tokens:
            s += c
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
        logger.error(f"Error, backtrack cycle should not return here: {s}")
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

    def _compute_legal_moves(self) -> tuple:

        """
        Defining 7 legal move sets:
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
        # True when ANY open ring (not just the one that could be closed this
        # turn) has already reached MAX_RING_LEN. backtrack_ring() only ever
        # updates must_close_cycle for self.open_cycles[-1] below, so with two
        # rings open at once the outer ring's length would otherwise never be
        # rechecked again until the inner ring closes - letting it grow
        # unboundedly past MAX_RING_LEN. Gates legal moves 3-7 further down.
        overlong_cycle = False
        for cycle in self.open_cycles[:-1]:
            other_cycle_len, _, _, _ = self.backtrack_ring(self.tokens.copy(), str(cycle))
            if other_cycle_len >= self.MAX_RING_LEN:
                overlong_cycle = True
        # Legal move 1: ring closure (only possible when at least one ring is open)
        if len(self.open_cycles) >= 1 :
            cycle_len, _, proper_atoms, bond_cost = self.backtrack_ring(self.tokens.copy(), str(self.open_cycles[-1]))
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
                        if cycle_len >= self.MIN_RING_LEN and proper_atoms >= 4:
                            mv = Move(atom = ' ', double_bond = False, triple_bond=False, open_branch = False, close_branch = False, ring = self.open_cycles[-1], move_type = MoveType.CLOSE_RING)
                            if bond_cost == 2:
                                mv.double_bond = True
                            legal_moves.append(mv)
                            can_play_end_cycle = True
                        if cycle_len >= self.MAX_RING_LEN:
                            must_close_cycle = True
            # if below is true, the only legal_move considered is ring closure
            if must_close_cycle and can_play_end_cycle and (not could_prevent_cycle_completion or self.nesting_open_covalence[-1] >= 1 + bond_cost) and self.nesting_open_covalence[-1] >= bond_cost:
                return legal_moves, None
        # must_close_cycle in isolation only covers the case where the top-of-
        # stack ring hit MAX_RING_LEN AND could legally close this turn (the
        # early return above); it stays False whenever closing isn't legal
        # right now (e.g. last_char == '='), which previously let that same
        # ring keep growing past MAX_RING_LEN. block_growth catches both that
        # case and any non-top overlong ring, and is used below to stop
        # legal moves 3-7 from extending any already-too-long ring further.
        block_growth = must_close_cycle or overlong_cycle
        # Legal move 2: close a nesting, prohibited when right after a nesting or a double link, or while a cycle is not closed yet
        if len(self.nesting_open_covalence) != 1 and self.nesting_cycle_to_close[-1] == 0 and not self.open_branch_asap:
            if last_char != '=' and last_char != '#' and last_char != '(' and not (could_prevent_cycle_completion and len(self.open_cycles) >0):
                mv = Move(atom = ' ', double_bond = False, triple_bond=False, open_branch = False, close_branch = True, ring = 0, move_type = MoveType.CLOSE_BRANCH)
                legal_moves.append(mv)
        # again: immediate RING closure as nesting closure is not considered as a legal move when self.nesting_cycle_to_close[-1] != 0
        if must_close_cycle and self.nesting_cycle_to_close[-1] != 0:
            return legal_moves, None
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
                return [mv], None
        # Legal move 4: adding an atom
        if not block_growth and (self.nesting_open_covalence[-1] >= 1 or last_char == '('):
            if not self.finish_asap or last_char in ('=', '(') or len(self.open_cycles) > 0 or (self.open_branch_asap and (last_char not in ATOMS)): # "(self.open_cycles.len() > 0 && !can_play_end_cycle) removed the clause on the end of cycle to avoid having too many forced cycles of size 5."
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
            if last_char != '=':
                mv = Move(atom = ' ', double_bond = True, triple_bond= False, open_branch = False, close_branch = False, ring = 0, move_type = MoveType.ADD_DOUBLE_BOND)
                legal_moves.append(mv)
        # Legal move 6: adding a triple bond
        if (self.nesting_open_covalence[-1] >= 3 or (last_char == '(' and self.nesting_open_covalence[-2] >= 2)) and not self.finish_asap and not block_growth:
        # Triple link is prohibited after a cycle starts.
            if last_char != '=' and last_char != '#':
                mv = Move(atom = ' ', double_bond = False, triple_bond= True, open_branch = False, close_branch = False, ring = 0, move_type = MoveType.ADD_TRIPLE_BOND)
                legal_moves.append(mv)
        # Legal move 6: opening a cycle
            # "Opening of a cycle, maximum 9."
            # if len(self.open_cycles) + self.closed_cycles < 9 and last_char != '(' and (last_char not in NUMBERS): # Initially, it stopped at '='
            if len(self.open_cycles) + self.closed_cycles < 9 and last_char != '(' and (last_char not in NUMBERS) and len(self.open_cycles) <=1: # May 29, constraining the software from opening a third ring two already open to avoid weirdly concatenated rings
                mv = Move(atom = ' ', double_bond = False, triple_bond= False, open_branch = False, close_branch = False, ring = len(self.open_cycles) + self.closed_cycles + 1, move_type = MoveType.OPEN_RING)
                legal_moves.append(mv)
        if self.PRUNING_MOVE_TR < 0.0:
            return legal_moves, None
        scored = [(mv, self._heuristic_or_none(mv)) for mv in legal_moves]
        # None = no information (unseen n-gram context): dropped, as before. A real
        # 0.0 (probability 1.0) must be kept; the old `heuri != 0.0` test could not
        # tell the two apart.
        kept = [(mv, h) for mv, h in scored if h is not None and math.exp(h) > self.PRUNING_MOVE_TR]
        if not kept and scored:
            kept = scored  # everything pruned: keep every move
        moves = [mv for mv, _ in kept]
        priors = [0.0 if h is None else h for _, h in kept]  # heuristic()'s "no information" value
        return moves, priors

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
            (si, _, _, _) = self.backtrack_ring(self.tokens.copy(), str(m.ring))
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
            # context (see NGRAM_UNOBSERVED_MOVE_LOG_SCORE).
            return NGRAM_UNOBSERVED_MOVE_LOG_SCORE
        return math.log(ret)
