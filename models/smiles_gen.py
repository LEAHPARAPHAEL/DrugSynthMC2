import json
import logging
import math
import re

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from rdkit import Chem
from rdkit.Chem import Lipinski
import rdkit.Chem.BRICS as BRICS

from dsmc.tools.mast_ngram import calc_mast_ngram, load_update_mast

from dsmc.constants import (
    ATOM_COVALENCE,
    ATOMS,
    FAILED_DOCKING_SCORE,
    FAILED_SYNTHESIS_SCORE,
    HEURISTIC_MODE,
    K_MAST,
    LEGAL_BONDS,
    MAST_NGRAM_LEN,
    MAST_PATH,
    MAX_RING_LEN,
    MIN_RING_LEN,
    NGRAM_LEN,
    NGRAM_UNOBSERVED_MOVE_LOG_SCORE,
    NUMBERS,
    PRUNING_MOVE_TR,
)

from dsmc.docking.docking import docking_score

from dsmc.synthesis.synthesis import synthesis_score

logger = logging.getLogger(__name__)

# S(=O)(=O) -> U
# S(=O) -> M
# Cl -> L
# C(F)(F)(F) -> W

ngrams_path = "ngrams/ngram_db_app_inv.json"

with open(ngrams_path, 'r') as f:
    ngrams = json.load(f)


def lipinski_rules_1_to_7(n_hbond_donor, n_hbond_acceptor, molecular_weight, n_atoms, n_rigid_bonds, n_rings):
    """The 7 Lipinski sub-scores shared by lipinskiness() and frag_lipinskiness()."""

    score = 0
    score += -max(n_hbond_donor - 5.0, 0.0) / 5.0 # highest score (when n_hbond_donor < 5) is 0.0
    score += -max(n_hbond_acceptor - 10.0, 0.0) / 10.0 # highest score (when n_hbond_accptor < 10) is 0.0
    score += -max(molecular_weight - 800.0, 0.0) / 800.0 # highest score (when molecular_weight < 800) is 0.0
    score += min(n_atoms, 30.0) / 30.0 # highest score = 1 (when n_atoms > 30)
    score += -max(n_atoms - 70.0, 0.0) / 70.0 # highest score = 0 (when n_atoms < 70)
    score += min(n_rigid_bonds, n_atoms / 6.0) / (n_atoms / 6.0)
    score += -max(n_rings - 5.0, 0.0) / 5.0
    return score


class MoveType(IntEnum):
    """Move-type code stored on Move.move_type."""
    CLOSE_RING = 0
    CLOSE_BRANCH = 1
    OPEN_BRANCH = 2
    ADD_BOUBLE_BOND = 3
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
    doubleLink: bool
    tripleLink: bool
    nesting: bool
    closeNesting: bool
    cycle: int

    move_type: Optional[int] = field(default=None, compare=False)

    def __hash__(self):
        return hash((self.atom, self.doubleLink, self.tripleLink, self.nesting, self.closeNesting, self.cycle))


class State:
    """play()/legal_moves()/heuristic() and the rest of the move-generation
    algorithm for the cyanide SMILES vocabulary.
    """

    CONSIDER_NON_TERM: bool = False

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
    K_MAST: float = K_MAST  # HEURISTIC_MODE == 'mast_ngram' docking-score weight

    @classmethod
    def new(cls):
        return cls()

    def __init__(self):

        self.SMILE = ['C']
        self.nestingOpenAtom = ['C']
        self.nestingOpenCovalence = [4]
        self.nestingCycleToClose = [0]
        self.openCycles = []
        self.openCyCosts = []
        self.closedCycles = 0
        self.seq = []
        self.open_nesting_ASAP = False
        self.finish_ASAP = False
        self.target_OtoC_ratio = -1.0
        self.target_NtoC_ratio = -1.0
        # Memo for legal_moves(); play() is the only thing that changes the
        # state those moves depend on, so it resets this.
        self._legal_cache = None

    def terminal(self) -> bool:

        return len(self.legal_moves()) == 0

    def kd_score(self, protein) -> float:

        try:
            smiles_str = self.smile_to_smile(self.SMILE)
            # num_files=1: one Vina worker per score call; todo check
            # whether running several workers per call is worth the cost.
            kd = docking_score(protein, smiles_str, 1)
        except Exception:
            logger.exception("Docking error")
            return FAILED_DOCKING_SCORE
        else:
            if HEURISTIC_MODE == 'mast_ngram':
                ngram_list = calc_mast_ngram(MAST_NGRAM_LEN, smiles_str)
                load_update_mast(f"{MAST_PATH}", ngram_list, kd)
            return kd


    def synth_score(self) -> float:

        try:
            smiles_str = self.smile_to_smile(self.SMILE)
            score = synthesis_score(smiles_str)
        except Exception:
            logger.exception("Synthesis check error")
            return FAILED_SYNTHESIS_SCORE
        else:
            return score

    def score(self) -> float:
        """Ranking scalar for lazy_nmcs_v3, higher = better (synth_score negated)."""
        return -self.synth_score()



    def frag_kdscore(self, protein, frag_mol):

        try:
            smiles = self.combinedFragSmiles(frag_mol)
            kd = docking_score(protein, smiles, 1)
            return kd
        except Exception:
            logger.exception("Error generating combined fragment SMILES or docking combined fragment")
            return FAILED_DOCKING_SCORE



    def combinedFragSmiles(self, frag_mol):

        try:
            dsmc_frag = self.fragFormatMol(self.SMILE, frag_mol)
            mol = next(BRICS.BRICSBuild(fragments=(dsmc_frag,frag_mol)))
            smiles = Chem.MolToSmiles(mol, kekuleSmiles = True)
            return smiles
        except Exception:
            logger.exception("Error generating combined fragment SMILES")
            return None

    def backtrackCycle(self, SMILE: list, last_open_cycle: str) -> tuple:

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
        for c in SMILE:
            s += c
        for i in range(len(SMILE)):
            indice = len(SMILE) - 1 - i
            if SMILE[indice] == last_open_cycle:
                cycle_encountered = True # ring opened
                if SMILE[indice-1] == '=':
                    bond_cost = 2 # the current nesting atom is to be connected to a double bond to close the ring
            if SMILE[indice] in NUMBERS:
                if SMILE[indice] in active_subcycles:
                    active_subcycles.pop()
                else:
                    active_subcycles.append(SMILE[indice])
            if SMILE[indice] == ')':
                right_current_nesting_level -= 1
                if cycle_encountered:
                    left_current_nesting_level -= 1
            if SMILE[indice] == '(':
                right_current_nesting_level += 1
                if right_current_nesting_level > 0:
                    right_current_nesting_level = 0
                if cycle_encountered:
                    left_current_nesting_level += 1
                    if left_current_nesting_level > 0:
                        left_current_nesting_level = 0
            if SMILE[indice] in ATOMS:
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
                    left_chain.append(SMILE[indice])
                    left_chain_id.append(indice)
                    cycle_length += 1
                    if len(active_subcycles) > 0:
                        improper_atoms += 1
                if right_current_nesting_level == 0:
                    right_chain.append(SMILE[indice])
                    right_chain_id.append(indice)
                    cycle_length += 1
                    if len(active_subcycles) > 0:
                        improper_atoms += 1
            if SMILE[indice] == '=':
                if left_current_nesting_level == 0 and cycle_encountered:
                    left_chain.append(SMILE[indice])
                    left_chain_id.append(indice)
                if right_current_nesting_level == 0:
                    right_chain.append(SMILE[indice])
                    right_chain_id.append(indice)
        logger.error(f"Error, backtrack cycle should not return here: {s}")
        # would_be_made_rigid = []
        return (cycle_length, False, cycle_length - improper_atoms, bond_cost)

    def fragFormatMol(self, SMILE, frag_mol):

        env = frag_mol._compenv
        env_str = f'[{env}*]'
        smiles = self.smile_to_smile(SMILE)
        fragformatsmiles = env_str + smiles
        dsmc_frag = Chem.MolFromSmiles(fragformatsmiles)
        return dsmc_frag

    def code(self, m):

        return m.move_type

    def play(self, m: Move):

        self._legal_cache = None
        addition = ' '
        if m.doubleLink and m.cycle == 0: # when m.cycle != 0, we are closing a ring which started with double bond, (i.e. with TWO sequential moves 'number' + '=', since ring opening cannot be accompanied by doulbeLink), therefore no need to add '=' to the smile.
            addition = '='
            if self.SMILE[len(self.SMILE) - 1] == '(':
                self.nestingOpenCovalence[-2] -= 1
            else:
                self.nestingOpenCovalence[-1] -= 1
        if m.tripleLink and m.cycle == 0:
            addition = '#'
            if self.SMILE[len(self.SMILE) - 1] == '(':
                self.nestingOpenCovalence[-2] -= 2
            else:
                self.nestingOpenCovalence[-1] -= 2
        if m.nesting:
            addition = '('
            self.nestingOpenCovalence[-1] -= 1
            self.nestingOpenCovalence.append(1)
            self.nestingOpenAtom.append('X')
            if self.open_nesting_ASAP:
                self.open_nesting_ASAP = False
                self.nestingCycleToClose.append(self.openCycles[-1])
            else:
                self.nestingCycleToClose.append(0)
        if m.closeNesting:
            addition = ')'
            self.nestingOpenCovalence.pop()
            self.nestingOpenAtom.pop()
            self.nestingCycleToClose.pop()
        if m.cycle != 0:
            addition = str(m.cycle)
            if m.cycle in self.openCycles:
                self.closedCycles += 1
                self.openCycles.remove(m.cycle)
                for i in range(len(self.nestingCycleToClose)):
                    if self.nestingCycleToClose[i] == m.cycle:
                        self.nestingCycleToClose[i] = 0
            else:
                self.open_nesting_ASAP = True
                self.openCycles.append(m.cycle)
            self.nestingOpenCovalence[-1] -= 1
            if m.doubleLink:
                self.nestingOpenCovalence[-1] -= 1
        if m.atom != ' ':
            addition = m.atom
            new_covalence = self.ATOM_COVALENCE.get(m.atom, 0)
            for i in range(len(self.SMILE)):
                last_char = self.SMILE[-1-i]
                if last_char == '=':
                    new_covalence -= 1
                if last_char == '#':
                    new_covalence -= 2
                else:
                    if last_char != '(':
                        if last_char != ')':
                            break
            self.nestingOpenCovalence[-1] = new_covalence
            self.nestingOpenAtom[-1] = m.atom
        self.SMILE.append(addition)
        if len(self.SMILE) > 60: # to be discussed
            self.finish_ASAP = True
        self.seq.append(m)

    def legal_moves(self) -> list:
        """Legal moves from this state (memoized until the next play()).

        terminal() and the search loops both ask for the move list of the same
        state back to back, and computing it is the expensive part (ring
        back-tracking plus one heuristic() per candidate), so it is computed
        once per state. Returns a fresh list each call so callers may not
        corrupt the memo.
        """
        cache = getattr(self, "_legal_cache", None)  # getattr: old pickled checkpoints lack it
        if cache is None:
            cache = self._legal_cache = self._compute_legal_moves()
        return list(cache)

    def _compute_legal_moves(self) -> list:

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
        last_char = self.SMILE[-1]
        second_last = 'x'
        if len(self.SMILE) > 1:
            second_last = self.SMILE[-2]
        # checking if there is an open nesting level that could continue afterwards.
        # If there isn't, end with a fluorine, or a double bond and a sulfur or oxygen,
        # while having an open cycle is prohibited.
        could_prevent_cycle_completion = True
        for i in range(len(self.nestingOpenCovalence)-1):
            # element in nestingCycleToClose = 0 when the cycle is closed (ie when the cycle number shows its second presence in the smile string), this 0 then popped when nesting closed
            if self.nestingCycleToClose[len(self.nestingOpenCovalence) -1-i] != 0:  # While there is at least one open cycle, there is a possibility that the cycle might be prevented from closing
                break
            if self.nestingOpenCovalence[-2-i] != 0: # when the cycle is already closed, if the last open covalence atom has at least one available bond, the molecule has capacity to continue growing
                could_prevent_cycle_completion = False
        can_play_end_cycle = False
        must_close_cycle = False
        # True when ANY open ring (not just the one that could be closed this
        # turn) has already reached MAX_RING_LEN. backtrackCycle() only ever
        # updates must_close_cycle for self.openCycles[-1] below, so with two
        # rings open at once the outer ring's length would otherwise never be
        # rechecked again until the inner ring closes - letting it grow
        # unboundedly past MAX_RING_LEN. Gates legal moves 3-7 further down.
        overlong_cycle = False
        for cycle in self.openCycles[:-1]:
            other_cycle_len, _, _, _ = self.backtrackCycle(self.SMILE.copy(), str(cycle))
            if other_cycle_len >= self.MAX_RING_LEN:
                overlong_cycle = True
        # Legal move 1: ring closure (only possible when at least one ring is open)
        if len(self.openCycles) >= 1 :
            cycle_len, _, proper_atoms, bond_cost = self.backtrackCycle(self.SMILE.copy(), str(self.openCycles[-1]))
            # bond_cost = valence needed to close the ring
            # if more than one ring is open, we need to make sure the atom at which the current ring is growing has capacity to close current ring + grow previous ring
            if not self.finish_ASAP or (len(self.openCycles) == 1 or self.nestingOpenCovalence[-1] >= 1 + bond_cost): # nestingOpenCovalence[-1] is the atom at which the cycle is growing
                if last_char != '=' and last_char != '#' and not (last_char == '(' and second_last == '=') and not (last_char == '(' and second_last == '#'): # only checking last_char and second_last if last_char != '='
                    # last_char != '=':
                    # "AIzynthfinder forbids "=(", only "(=" is allowed."
                    # "Closing a cycle is prohibited if it blocks everything afterwards."
                    if not (
                        len(self.openCycles) > 1 and could_prevent_cycle_completion and self.nestingOpenCovalence[-1] <= bond_cost
                        ) and (self.nestingOpenCovalence[-1] >= 1 + bond_cost - 1):
                        if cycle_len >= self.MIN_RING_LEN and proper_atoms >= 4:
                            mv = Move(atom = ' ', doubleLink = False, tripleLink=False, nesting = False, closeNesting = False, cycle = self.openCycles[-1], move_type = MoveType.CLOSE_RING)
                            if bond_cost == 2:
                                mv.doubleLink = True
                            legal_moves.append(mv)
                            can_play_end_cycle = True
                        if cycle_len >= self.MAX_RING_LEN:
                            must_close_cycle = True
            # if below is true, the only legal_move considered is ring closure
            if must_close_cycle and can_play_end_cycle and (not could_prevent_cycle_completion or self.nestingOpenCovalence[-1] >= 1 + bond_cost) and self.nestingOpenCovalence[-1] >= bond_cost:
                return legal_moves
        # must_close_cycle in isolation only covers the case where the top-of-
        # stack ring hit MAX_RING_LEN AND could legally close this turn (the
        # early return above); it stays False whenever closing isn't legal
        # right now (e.g. last_char == '='), which previously let that same
        # ring keep growing past MAX_RING_LEN. block_growth catches both that
        # case and any non-top overlong ring, and is used below to stop
        # legal moves 3-7 from extending any already-too-long ring further.
        block_growth = must_close_cycle or overlong_cycle
        # Legal move 2: close a nesting, prohibited when right after a nesting or a double link, or while a cycle is not closed yet
        if len(self.nestingOpenCovalence) != 1 and self.nestingCycleToClose[-1] == 0 and not self.open_nesting_ASAP:
            if last_char != '=' and last_char != '#' and last_char != '(' and not (could_prevent_cycle_completion and len(self.openCycles) >0):
                mv = Move(atom = ' ', doubleLink = False, tripleLink=False, nesting = False, closeNesting = True, cycle = 0, move_type = MoveType.CLOSE_BRANCH)
                legal_moves.append(mv)
        # again: immediate RING closure as nesting closure is not considered as a legal move when self.nestingCycleToClose[-1] != 0
        if must_close_cycle and self.nestingCycleToClose[-1] != 0:
            return legal_moves
        # Legal move 3: open a nesting which is the only legal move when the 'open_nesting_ASAP' flag == True
        # "AIzynthfinder forbids "=(", only "(=" is allowed."
        if self.nestingOpenCovalence[-1] >= 1 or last_char == '(':
                # opening of a nesting, prohibited in finish ASAP
            if not block_growth and last_char != '(' and last_char != '#' and last_char != '=' and (not self.finish_ASAP or (must_close_cycle and not can_play_end_cycle)):
                mv = Move(atom = ' ', doubleLink = False, tripleLink=False, nesting = True, closeNesting = False, cycle = 0, move_type = MoveType.OPEN_BRANCH)
                legal_moves.append(mv)
            if self.open_nesting_ASAP and (last_char in ATOMS):
                # if open_nesting_ASAP, legal_move only includes open nesting
                mv = Move(atom = ' ', doubleLink = False, tripleLink=False, nesting = True, closeNesting = False, cycle = 0, move_type = MoveType.OPEN_BRANCH)
                return [mv]
        # Legal move 4: adding an atom
        if not block_growth and (self.nestingOpenCovalence[-1] >= 1 or last_char == '('):
            if not self.finish_ASAP or last_char in ('=', '(') or len(self.openCycles) > 0 or (self.open_nesting_ASAP and (last_char not in ATOMS)): # "(self.openCycles.len() > 0 && !can_play_end_cycle) removed the clause on the end of cycle to avoid having too many forced cycles of size 5."
                for i in self.ATOM_CANDIDATES:
                    atom_type = self.ATOM_MOVE_TYPES.get(i)
                    # conditions for F, L -> Cl, W -> C(F)(F)(F) that would prohibit addition of the three atoms # single valence
                    condition1 = (
                        self.nestingCycleToClose[-1] != 0 or # a ring is opened and not closed yet
                        (len(self.openCycles) > 0 and could_prevent_cycle_completion) or
                        self.open_nesting_ASAP or
                        last_char == '=' or
                        (last_char == '(' and second_last == '=') or
                        last_char == '#' or
                        (last_char == '(' and second_last == '#')
                    )
                    # conditions for O, U -> S(=O)(=O), M -> S(=O) # double valence
                    condition2 = (
                        (self.finish_ASAP and last_char != '=' and not could_prevent_cycle_completion) or
                        (len(self.openCycles) > 0 and could_prevent_cycle_completion) or
                        (last_char == '=' and self.nestingCycleToClose[-1] != 0) or # ie the atom to be added needs capacity to grow the cycle
                        (last_char == '=' and self.open_nesting_ASAP) or
                         last_char == '#' or
                         (second_last == '#' and last_char == '(') # the atom to be added needs capacity to open nesting
                    )
                    if not ((i in ('F','L','W') and condition1) or (i in ('O','U','M') and condition2)):
                        prev_atom = self.nestingOpenAtom[-1] # previous atom that the new atom is to bond to
                        n = 0
                        while prev_atom == 'X': # placeholder atom when nesting opened
                            n += 1
                            prev_atom = self.nestingOpenAtom[len(self.nestingOpenCovalence) -1-n]
                        bondType = 1
                        if last_char == '=':
                            bondType = 2
                        if last_char == '#':
                            bondType = 3
                        if ((i, prev_atom, bondType) in LEGAL_BONDS) or ((prev_atom, i, bondType) in LEGAL_BONDS) or i == 'U' or i == 'M' or i == 'L' or i == 'W':
                            mv = Move(atom = i, doubleLink = False, tripleLink=False, nesting = False, closeNesting = False, cycle = 0, move_type = atom_type)
                            legal_moves.append(mv)
        # Legal move 5: adding a double bond
        # Double link and cycle opening are prohibited in finish ASAP."
        if (self.nestingOpenCovalence[-1] >= 2 or (last_char == '(' and self.nestingOpenCovalence[-2] >= 1)) and not self.finish_ASAP and not block_growth:
             # Double link is prohibited after a cycle starts.
            if last_char != '=':
                mv = Move(atom = ' ', doubleLink = True, tripleLink= False, nesting = False, closeNesting = False, cycle = 0, move_type = MoveType.ADD_BOUBLE_BOND)
                legal_moves.append(mv)
        # Legal move 6: adding a triple bond
        if (self.nestingOpenCovalence[-1] >= 3 or (last_char == '(' and self.nestingOpenCovalence[-2] >= 2)) and not self.finish_ASAP and not block_growth:
        # Triple link is prohibited after a cycle starts.
            if last_char != '=' and last_char != '#':
                mv = Move(atom = ' ', doubleLink = False, tripleLink= True, nesting = False, closeNesting = False, cycle = 0, move_type = MoveType.ADD_TRIPLE_BOND)
                legal_moves.append(mv)
        # Legal move 6: opening a cycle
            # "Opening of a cycle, maximum 9."
            # if len(self.openCycles) + self.closedCycles < 9 and last_char != '(' and (last_char not in NUMBERS): # Initially, it stopped at '='
            if len(self.openCycles) + self.closedCycles < 9 and last_char != '(' and (last_char not in NUMBERS) and len(self.openCycles) <=1: # May 29, constraining the software from opening a third ring two already open to avoid weirdly concatenated rings
                mv = Move(atom = ' ', doubleLink = False, tripleLink= False, nesting = False, closeNesting = False, cycle = len(self.openCycles) + self.closedCycles + 1, move_type = MoveType.OPEN_RING)
                legal_moves.append(mv)
        if self.PRUNING_MOVE_TR >= 0.0:
            legal_moves_copy = legal_moves.copy()
            vecbackup = legal_moves.copy()
            legal_moves.clear()
            for mv in legal_moves_copy:
                # None = no information (unseen n-gram context): dropped, as
                # before. A real 0.0 (probability 1.0) must be kept; the old
                # `heuri != 0.0` test could not tell the two apart.
                heuri = self._heuristic_or_none(mv)
                if heuri is not None and math.exp(heuri) > self.PRUNING_MOVE_TR:
                    legal_moves.append(mv)
            if len(legal_moves) == 0 and len(vecbackup) > 0:
                legal_moves = vecbackup
        return legal_moves

    def smile_to_smile(self, SMILE: list) -> str:

        """
        Convert SMILE list to real smile string, whilst converting shortcut representations.
        """
        smile = ""
        for i in SMILE:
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

    def lipinskiness(self) -> float:

        """
        Calculate Lipinskiness score for a generated molecule, which is the total score of 9 sub-scores,
        best possible Lipinskiness score is 2
        """
        if not self.nestingCycleToClose:
            return -2.0
        smile = self.smile_to_smile(self.SMILE)
        # todo: legal_moves() returning empty (this state's definition of
        # "terminal") doesn't guarantee RDKit considers the SMILES valid -
        # MolFromSmiles then logs a parse error straight to stderr (not
        # through `logger`, since it's RDKit's own C++ logging) and
        # returns None, handled below. Seen during random-playout testing,
        # e.g. "CC=CC=C(C(=O)O)C1C(=S" -> "extra open parentheses". Worth
        # investigating why play()/legal_moves() allow a branch to stay
        # open at termination, but not fixed here.
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            return -2.0
        mol = Chem.rdmolops.AddHs(mol)
        n_hbond_donor = Lipinski.NumHDonors(mol)
        n_hbond_acceptor = Lipinski.NumHAcceptors(mol)
        n_atoms = Chem.rdMolDescriptors.CalcNumAtoms(mol)
        molecular_weight = Chem.rdMolDescriptors.CalcExactMolWt(mol)
        carbon_count, nitro_count, oxygen_count = self.atom_counts()
        n_rigid_bonds = 0
        n_rings = 0
        for i in self.SMILE:
            if i in ['=', '#']:
                n_rigid_bonds += 1
            if i in NUMBERS:
                n_rings += 0.5
        lipinski_sc = lipinski_rules_1_to_7(
            n_hbond_donor, n_hbond_acceptor, molecular_weight, n_atoms, n_rigid_bonds, n_rings
        )
        # 8th rule: self.target_NtoC_ratio - NtoC_ratio).abs() < 0.1
        # (skipped when there is no carbon: the ratio is undefined)
        if self.target_NtoC_ratio >= 0.0 and carbon_count > 0:
            NtoC_ratio = nitro_count/carbon_count
            lipinski_sc += -max(abs(self.target_NtoC_ratio - NtoC_ratio) - 0.1, 0.0) # highest score = 0 (when abs(target_NtoC_ratio - NtoC_ratio) < 0.1)
        # 9th rule: abs(target_OtoC_ratio - OtoC_ratio) < 0.1
        if self.target_OtoC_ratio >= 0.0 and carbon_count > 0:
            OtoC_ratio = oxygen_count/carbon_count
            lipinski_sc += -max(abs(self.target_OtoC_ratio - OtoC_ratio) - 0.1, 0.0) # highest score = 0 (when abs(target_OtoC_ratio - OtoC_ratio) < 0.1)
        return lipinski_sc

    def atom_counts(self) -> tuple:
        """(carbon, nitrogen, oxygen) atom counts of the SMILES built so far,
        expanding the shortcut tokens: U = S(=O)(=O) -> 2 O, M = S(=O) -> 1 O,
        W = C(F)(F)(F) -> 1 C. Single source of truth for the O:C / N:C ratios
        used by lipinskiness() and by run_search's FDA-distribution bins."""
        carbon = nitrogen = oxygen = 0
        for token in self.SMILE:
            if token == 'C' or token == 'W':
                carbon += 1
            elif token == 'N':
                nitrogen += 1
            elif token == 'O' or token == 'M':
                oxygen += 1
            elif token == 'U':
                oxygen += 2
        return carbon, nitrogen, oxygen

    def frag_lipinskiness(self, combined_smiles) -> float:

        """
        Calculate Lipinskiness score for a generated molecule, which is the total score of 9 sub-scores,
        best possible Lipinskiness score is 2
        """
        if not combined_smiles:
            return -2.0
        mol = Chem.MolFromSmiles(combined_smiles)
        if mol is None:
            return -2.0
        mol = Chem.rdmolops.AddHs(mol)
        n_hbond_donor = Lipinski.NumHDonors(mol)
        n_hbond_acceptor = Lipinski.NumHAcceptors(mol)
        n_atoms = Chem.rdMolDescriptors.CalcNumAtoms(mol)
        molecular_weight = Chem.rdMolDescriptors.CalcExactMolWt(mol)
        n_rigid_bonds = 0
        n_rings = Chem.rdMolDescriptors.CalcNumRings(mol)
        for s in combined_smiles:
            if s == '=' or s == '#':
                n_rigid_bonds +=1
        return lipinski_rules_1_to_7(
            n_hbond_donor, n_hbond_acceptor, molecular_weight, n_atoms, n_rigid_bonds, n_rings
        )

    def heuristic(self, m: Move) -> float:
        """Log-score of a move; 0.0 when the heuristic has no information."""
        value = self._heuristic_or_none(m)
        return 0.0 if value is None else value

    def _heuristic_or_none(self, m: Move):
        """heuristic() but returning None (not 0.0) when there is no information,
        so legal_moves() can tell "unknown" apart from log(1.0) == 0.0."""

        mv = 'a'
        if m.doubleLink:
            mv = '='
        if m.nesting:
            mv = '('
        if m.closeNesting:
            mv = ')'
        if m.cycle !=0:
            mv = 'X'
        if m.atom != ' ':
            mv = m.atom
        if m.tripleLink:
            mv = '#'
        if HEURISTIC_MODE == "ngram" or HEURISTIC_MODE == "mast_ngram":
            s = ""
            if mv == 'X' and (m.cycle in self.openCycles):
                (si, _, _, _) = self.backtrackCycle(self.SMILE.copy(), str(m.cycle))
                log_prob = self.RING_SIZE_LOG_PROBS.get(si)
                if log_prob is not None:
                    return log_prob
            for i in range(self.NGRAM_LEN):
                if len(self.SMILE) > self.NGRAM_LEN - i - 1:
                    if self.SMILE[-(self.NGRAM_LEN-i)] in NUMBERS:
                        s += 'X'
                    else:
                        s += self.SMILE[-(self.NGRAM_LEN-i)]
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
            if HEURISTIC_MODE == "ngram":
                return math.log(ret)
            elif HEURISTIC_MODE == "mast_ngram":
                try:
                    with open(MAST_PATH, 'r') as f:
                        mast_dict = json.load(f)
                except FileNotFoundError:
                    return math.log(ret)
                dockings = mast_dict.get(s[-(MAST_NGRAM_LEN-1):]+mv)
                if dockings is None or len(dockings) ==0:
                    return math.log(ret)
                ave_dockings = sum(dockings)/len(dockings)
                return math.log(ret) + self.K_MAST * ave_dockings
        return None
