"""Soundness of the molecule-building game (game/smiles_gen.py).

The properties the generator must have, checked against an INDEPENDENT reference model
of the token list (`reference`, which shares no code with State's own bookkeeping):

* no dead end: a state without legal moves is a complete molecule (no open ring or
  branch, no pending bond), and RDKit accepts it;
* every reachable state can still be finished with finish-mode moves (`finishable`), and
  the finish-mode moves are always legal in normal mode (so the guarantee holds when the
  token budget runs out);
* every prefix is well formed (no `#=`, no empty branch, no valence overflow);
* every ring closure closes a cycle of MIN_RING_LEN..MAX_RING_LEN atoms (measured on the
  molecular graph, not with State's own ring counter);
* every bond between plain atoms (C N O S F) is in `LEGAL_BONDS` (between all atoms, the shortcut
  tokens as their elements, when `game.shortcuts_use_bond_table` is on);
* the settings of the `game` section (token budget, ring limits, ring opening valence, open rings)
  are really read from the configuration, nothing is hard-coded.

The first rounds of the exhaustive/randomized survey that found the old defects are in
the change log of the root CLAUDE.md.
"""

import collections
import logging
import random

import pytest
from rdkit import Chem, RDLogger

from game import smiles_gen as G
from game import rings
from game.rules import ATOM_COUNTS, LEGAL_BONDS, SHORTCUT_ELEMENT, bond_allowed
from utils.sampling import softmax_choice

import helpers

RDLogger.DisableLog("rdApp.*")

ATOM_VALENCE = {"C": (4, 0), "N": (3, 0), "O": (2, 0), "F": (1, 0), "S": (2, 0),
                "U": (6, 4), "M": (4, 2), "L": (1, 0), "W": (4, 3)}   # (valence, used by its own =O / F)
DIGITS = set("123456789")
BOND_ORDER = {None: 1, "=": 2, "#": 3}


def token_of(move):
    """The token a Move appends."""
    if move.atom != " ":
        return move.atom
    if move.ring:
        return str(move.ring)
    if move.open_branch:
        return "("
    if move.close_branch:
        return ")"
    return "=" if move.double_bond else "#"


def reference(tokens):
    """Independent parse of a token list: errors, completeness, ring-closure sizes, bonds."""
    errors, adjacency, elements, free, bonds, closures = [], collections.defaultdict(list), [], [], [], []
    current, stack, bond, rings, previous = None, [], None, {}, None
    for i, token in enumerate(tokens):
        if token in ATOM_VALENCE:
            index = len(elements)
            elements.append(token)
            free.append(ATOM_VALENCE[token][0] - ATOM_VALENCE[token][1])
            if current is not None:
                order = BOND_ORDER[bond]
                free[current] -= order
                free[index] -= order
                adjacency[current].append(index)
                adjacency[index].append(current)
                bonds.append((elements[current], token, order))
            elif bond:
                errors.append("bond before the first atom")
            bond, current = None, index
        elif token in ("=", "#"):
            if bond is not None:
                errors.append(f"two bond symbols at {i}")
            bond = token
        elif token == "(":
            if bond is not None:
                errors.append(f"bond symbol before '(' at {i}")
            if previous == "(":
                errors.append(f"'((' at {i}")
            stack.append(current)
        elif token == ")":
            if bond is not None:
                errors.append(f"bond symbol before ')' at {i}")
            if previous == "(":
                errors.append(f"empty branch at {i}")
            if stack:
                current = stack.pop()
            else:
                errors.append(f"unbalanced ')' at {i}")
        elif token in DIGITS:
            if token in rings:
                other, opening_order = rings.pop(token)
                order = BOND_ORDER[bond] if bond else opening_order
                distance = {other: 0}
                queue = [other]
                for x in queue:               # shortest path other -> current before the closing bond
                    for y in adjacency[x]:
                        if y not in distance:
                            distance[y] = distance[x] + 1
                            queue.append(y)
                closures.append(distance.get(current, 10 ** 6) + 1)
                if order > opening_order:
                    free[other] -= order - opening_order
                free[current] -= order
                adjacency[other].append(current)
                adjacency[current].append(other)
                bonds.append((elements[other], elements[current], order))
            else:
                rings[token] = (current, BOND_ORDER[bond])
                free[current] -= BOND_ORDER[bond]
            bond = None
        else:
            errors.append(f"unknown token {token!r}")
        previous = token
    errors += [f"valence overflow on atom {a} ({elements[a]})" for a, f in enumerate(free) if f < 0]
    complete = not errors and not stack and not rings and bond is None and previous != "("
    return {"errors": errors, "complete": complete, "closures": closures, "bonds": bonds}


def _errors(caplog):
    """ERROR records of the generator: the 'no finishable move' invariant violation is logged, not raised."""
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


def legal_key(move):
    return (move.atom, move.double_bond, move.triple_bond, move.open_branch, move.close_branch, move.ring)


def replay(tokens):
    """Play the token list from the start; returns (state, index of the first illegal token or None)."""
    state = G.State.new()
    for i, token in enumerate(tokens[1:], 1):
        move = next((m for m in state.legal_moves() if token_of(m) == token), None)
        if move is None:
            return state, i
        state.play(move)
    return state, None


class Problems(collections.Counter):
    """What went wrong, with one example each."""

    def __init__(self):
        super().__init__()
        self.examples = {}

    def add(self, what, state):
        self[what] += 1
        self.examples.setdefault(what, "".join(state.tokens))

    def __str__(self):
        return "; ".join(f"{n} x {what} (e.g. {self.examples[what]})" for what, n in self.items())


def check_state(state, problems):
    """Every property that must hold in each reachable state; returns its legal moves."""
    parsed = reference(state.tokens)
    for error in parsed["errors"]:
        problems.add("prefix: " + error.split(" at")[0].split(" on")[0], state)
    moves = state.legal_moves()
    if len({legal_key(m) for m in moves}) != len(moves):
        problems.add("duplicate legal moves", state)
    if not G.finishable(state.clone()):
        problems.add("state is not finishable", state)
    if not state.finish_asap and not state.is_complete():
        # when the token budget runs out the rules switch to finish mode: it must still have a move
        # that keeps the molecule finishable (the finish-mode moves need not all be normal-mode moves:
        # with two rings open and the inner one at the maximum, normal mode forces its closure, which
        # finish mode only allows with one more free valence)
        finish = state.clone()
        finish.finish_asap = True
        if not any(state._keeps_finishable(m) for m in finish._rule_moves()[0]):
            problems.add("no finishable move once the token budget runs out", state)
    if not parsed["errors"] and parsed["complete"] != state.is_complete():
        problems.add("is_complete() disagrees with the reference parser", state)
    if not moves:
        if not parsed["complete"]:
            problems.add("DEAD END (no legal move, not a complete molecule)", state)
        elif Chem.MolFromSmiles(state.to_smiles()) is None:
            problems.add("terminal state RDKit rejects", state)
        for size in parsed["closures"]:
            if not state.MIN_RING_LEN <= size <= state.MAX_RING_LEN:
                problems.add(f"ring closure of {size} atoms", state)
        for a, b, order in parsed["bonds"]:
            if state.SHORTCUTS_USE_BOND_TABLE:       # the shortcut tokens bond as the elements they stand for
                a, b = SHORTCUT_ELEMENT.get(a, a), SHORTCUT_ELEMENT.get(b, b)
            elif not all(x in "CNOSF" for x in (a, b)):
                continue                             # by default the shortcut tokens are exempt
            if (a, b, order) not in LEGAL_BONDS and (b, a, order) not in LEGAL_BONDS:
                problems.add(f"bond {a}-{b} of order {order} is not in LEGAL_BONDS", state)
    return moves


@pytest.fixture(params=["no pruning", "ngram pruning"])
def rules(request, monkeypatch):
    """The game with the n-gram pruning off, then on (synthetic table, as in the other tests)."""
    if request.param == "no pruning":
        monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    else:
        monkeypatch.setattr(G.State, "NGRAMS", helpers.build_ngram_table(60))
    return request.param


# ---------------------------------------------------------------- the invariants

def test_exhaustive_to_seven_tokens(monkeypatch, caplog):
    """EVERY state reachable within 7 tokens (pure rules) satisfies all the properties."""
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    problems, terminals, stack = Problems(), 0, [G.State.new()]
    while stack:
        state = stack.pop()
        moves = check_state(state, problems)
        terminals += not moves
        if len(state.tokens) < 7:
            for move in moves:
                child = state.clone()
                child.play(move)
                stack.append(child)
    assert not problems, str(problems)
    assert terminals > 1000
    assert not _errors(caplog)


def test_random_walks_never_dead_end_and_stay_valid(rules, caplog):
    """Walks that avoid the terminating atoms (so molecules grow into the 60-token finish
    regime); 30 % are switched to finish mode at a random step."""
    rng, problems, longest = random.Random(5), Problems(), 0
    for _ in range(250):
        state, switch, step = G.State.new(), (rng.randrange(45) if rng.random() < 0.3 else None), 0
        while True:
            if step == switch:
                state.finish_asap = True
                state._reset_memos()
            moves = check_state(state, problems)
            if not moves:
                break
            growing = [m for m in moves if m.atom not in ("F", "L", "W", "U", "M", "O")]
            if growing and rng.random() < 0.9:
                moves = growing
            state.play(moves[rng.randrange(len(moves))])
            step += 1
        longest = max(longest, len(state.tokens))
    assert not problems, str(problems)
    assert longest > (40 if rules == "no pruning" else 20)   # the walks do reach long molecules
    assert not _errors(caplog)


def test_heuristic_guided_playouts_never_dead_end(rules, caplog):
    """The playout the searches use (softmax over the n-gram priors)."""
    rng, problems = random.Random(8), Problems()
    for _ in range(120):
        state = G.State.new()
        while True:
            moves = check_state(state, problems)
            if not moves:
                break
            weights = [1.0 * p for p in state.move_log_priors()]
            state.play(moves[softmax_choice(weights, rng=rng)])
    assert not problems, str(problems)
    assert not _errors(caplog)


def test_finishable_shortcut_agrees_with_the_full_search(rules):
    """`finishable` answers ring-free states without searching; the search must agree."""
    rng, checked = random.Random(2), 0
    for _ in range(80):
        state = G.State.new()
        while True:
            moves = state.legal_moves()
            if not moves:
                break
            for move in moves:
                child = state.clone()
                child.play(move)
                assert G.finishable(child.clone()) == G.finishable(child.clone(), shortcut=False)
                checked += 1
            state.play(moves[rng.randrange(len(moves))])
    assert checked > 1000


def test_finishable_memo_key_loses_no_information(monkeypatch):
    """`finishable` memoizes on `State._finish_key` (atom letters abstracted away); the answer must be
    the plain search's, also for the moves the rules offer but the lookahead refuses (the unfinishable
    states are the ones a wrong key would get wrong). A one-off run compared a million such states."""
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    rng, checked, refused = random.Random(4), 0, 0
    for _ in range(150):
        state = G.State.new()
        while True:
            moves = state.legal_moves()
            if not moves:
                break
            for move in state._rule_moves()[0]:
                child = state.clone()
                child.play(move)
                if child.open_cycles:
                    answer = G.finishable(child.clone())
                    assert answer == G.finishable(child.clone(), shortcut=False), "".join(child.tokens)
                    checked += 1
                    refused += not answer
            growing = [m for m in moves if m.atom not in ("F", "L", "W", "U", "M", "O")]
            if growing and rng.random() < 0.9:
                moves = growing
            state.play(moves[rng.randrange(len(moves))])
    assert checked > 3000 and refused > 40


@pytest.mark.parametrize("text, expected", [
    ("C", True), ("CC", True), ("CC(C)", True), ("CC(C)C", True), ("C1C(CCC1)", True),
    ("CC(C", False), ("C1C(", False), ("C1C(CCC", False), ("C1C(CCC1", False), ("CC=", False), ("CC#", False),
])
def test_a_state_is_complete_only_when_nothing_is_open(text, expected):
    """Open branch, open ring, pending bond: not complete."""
    state, bad = replay(list(text))
    assert bad is None, f"{text} is not a legal prefix"
    assert state.is_complete() == expected


# ---------------------------------------------------------------- the defects found 2026-12-04

def test_no_double_bond_after_a_triple_bond():
    state, bad = replay(list("C#"))
    assert bad is None
    assert not any(m.double_bond or m.triple_bond for m in state.legal_moves())   # "C#=N" was possible
    assert [token_of(m) for m in state.legal_moves()] == ["C", "N"]


def test_triple_bond_stays_possible_outside_rings():
    """Finish mode forgot that an atom must follow '#' (it only knew '='): with the lookahead
    that would have banned every triple bond outside an open ring."""
    assert replay(list("CC#N"))[1] is None
    assert G.finishable(replay(list("CC#"))[0].clone())


@pytest.mark.parametrize("old_dead_end", ["C1#N", "C1=S", "C1(=C=C=S", "C1C(N=NC2(SC"])
def test_old_dead_ends_cannot_be_reached(old_dead_end):
    """Terminal states of the old rules with an open ring/branch (RDKit: extra open parentheses...)."""
    assert replay(list(old_dead_end))[1] is not None


def test_a_ring_is_never_longer_than_the_maximum():
    """The old rules closed this ring with 8 atoms (the maximum was only enforced when closing was possible)."""
    assert replay(list("C=1(SCS(NCSN1))UL"))[1] is not None
    problems, rng = Problems(), random.Random(3)
    for _ in range(300):
        state = G.State.new()
        while state.legal_moves():
            state.play(state.legal_moves()[rng.randrange(len(state.legal_moves()))])
        for size in reference(state.tokens)["closures"]:
            if not G.State.MIN_RING_LEN <= size <= G.State.MAX_RING_LEN:
                problems.add(f"ring of {size} atoms", state)
    assert not problems, str(problems)


# C's own molecules (the cyanide reference generator), written as State tokens (one character each)
FUSED_5_7_RINGS = "C1(C=NC2N(CNC2=N1)SW)W"                                       # ring 1 closes over the closed ring 2: 6 atoms, 11 tokens apart
EIGHT_RING_HIDDEN_BY_A_SHORTCUT = "CSCC1=N(SC2C(=NN(C(OU2)=C1)SC3=N(SCCN=C3N(CC(L)=NO)UML))C=CN=C)"   # ring 1 is 8 atoms once ring 2 is closed


def test_ring_size_is_the_shortest_cycle_not_the_text_between_the_digits(monkeypatch):
    """A ring closed over an inner closed ring is smaller than the number of atoms written
    between its digits: the limit must follow the molecule, or valid fused rings are lost
    (the first version of the limit counted written atoms and refused them)."""
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    assert replay(list(FUSED_5_7_RINGS))[1] is None
    state, _ = replay(list("C1(C=NC2N(CNC2=N"))
    assert state.ring_size(1) == 6
    assert reference(list(FUSED_5_7_RINGS))["closures"] == [5, 6]


def test_a_ring_that_is_too_big_only_once_the_inner_ring_is_closed_is_refused(monkeypatch):
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    assert 8 in reference(list(EIGHT_RING_HIDDEN_BY_A_SHORTCUT))["closures"]
    assert replay(list(EIGHT_RING_HIDDEN_BY_A_SHORTCUT))[1] is not None


@pytest.mark.parametrize("low, high", [(3, 5), (4, 6), (6, 8), (5, 5)])
def test_ring_limits_come_from_the_settings_not_from_the_code(monkeypatch, caplog, low, high):
    """`min_ring_len` / `max_ring_len` are configuration: every closure is inside them, whatever
    they are, and no state is a dead end."""
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    monkeypatch.setattr(G.State, "MIN_RING_LEN", low)
    monkeypatch.setattr(G.State, "MAX_RING_LEN", high)
    rng, problems, closures = random.Random(11), Problems(), collections.Counter()
    for _ in range(150):
        state = G.State.new()
        while True:
            moves = check_state(state, problems)
            if not moves:
                break
            growing = [m for m in moves if m.atom not in ("F", "L", "W", "U", "M", "O")]
            if growing and rng.random() < 0.9:
                moves = growing
            state.play(moves[rng.randrange(len(moves))])
        closures.update(reference(state.tokens)["closures"])
    assert not problems, str(problems)
    assert closures and set(closures) <= set(range(low, high + 1)), closures
    assert not _errors(caplog)


def test_an_unclosable_ring_is_never_finishable_and_the_search_stays_short(monkeypatch):
    """A state whose open ring has outgrown the limit is refused at once (no exploration of
    ever longer chains), and the verdict agrees with a brute-force search of the completions."""
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    state = G.State.new()                              # built by hand: the rules never lead here
    for token in "1(CCCCCCC":                          # ring of 8 atoms written, no digit can close it within 7
        state.play(G.Move(atom=token if token in "CNOS" else " ", double_bond=False, triple_bond=False,
                          open_branch=token == "(", close_branch=False, ring=1 if token == "1" else 0,
                          move_type=G.MoveType.OPEN_RING if token == "1" else
                          (G.MoveType.OPEN_BRANCH if token == "(" else G.MoveType.ADD_ATOM_C)))
    assert state.ring_size(1) == 8
    assert G.finishable(state.clone()) is False
    after = state.clone()
    after.finish_asap = True
    assert after.ring_unclosable()

    def completable(st, budget):                      # brute force over finish-mode moves, no ring-size pruning
        if st.is_complete():
            return True
        if budget == 0:
            return False
        for move in st._rule_moves()[0]:
            child = st.clone()
            child.play(move)
            if completable(child, budget - 1):
                return True
        return False
    assert not completable(after, 4)


def test_ring_size_limits_are_part_of_the_memo_key(monkeypatch):
    """`finishable` memoizes per token sequence: changing the ring limits must not reuse old answers."""
    state, _ = replay(list("C1CCC"))
    assert G.finishable(state.clone())
    monkeypatch.setattr(G.State, "MAX_RING_LEN", G.State.MIN_RING_LEN - 1)   # no ring can be closed any more
    assert not G.finishable(state.clone())


def test_finish_mode_moves_are_a_safety_net():
    """`_finish_moves()` (the finish-mode moves that keep the state finishable) exist in every
    incomplete state and are legal; and if the normal rules ever offered nothing finishable,
    they are what `legal_moves()` falls back to."""
    class Poisoned(G.State):          # normal mode offers only sulfur; finish mode is untouched
        def _rule_moves(self):
            moves, prunable = super()._rule_moves()
            return ([m for m in moves if m.atom == "S"] if not self.finish_asap else moves), prunable

    plain, state = G.State.new(), Poisoned()
    for token in ("1", "="):                                          # "C1=": the old dead end "C1=S"
        move = next(m for m in plain.legal_moves() if token_of(m) == token)
        plain.play(move)
        state.play(move)
    assert state.tokens == ["C", "1", "="]
    offered = state._rule_moves()[0]
    assert [m.atom for m in offered] == ["S"] and not state._keeps_finishable(offered[0])
    legal = state.legal_moves()
    assert legal and "S" not in {m.atom for m in legal}               # the poisoned move was refused ...
    assert {legal_key(m) for m in legal} == {legal_key(m) for m in state._finish_moves()}   # ... the finish moves took over

    rng = random.Random(1)
    for _ in range(40):                                                # and they exist wherever the molecule is unfinished
        walker = G.State.new()
        while walker.legal_moves():
            if not walker.is_complete():
                assert walker._finish_moves()
            walker.play(walker.legal_moves()[rng.randrange(len(walker.legal_moves()))])


# ---------------------------------------------------------------- the settings of the `game` section

def walk_until_done(rng, problems, molecules=120, on_state=None):
    """Random walks that prefer to keep growing, every state checked; returns the finished states."""
    done = []
    for _ in range(molecules):
        state = G.State.new()
        while True:
            moves = check_state(state, problems)
            if on_state:
                on_state(state)
            if not moves:
                break
            growing = [m for m in moves if m.atom not in ("F", "L", "W", "U", "M", "O")]
            if growing and rng.random() < 0.9:
                moves = growing
            state.play(moves[rng.randrange(len(moves))])
        done.append(state)
    return done


@pytest.mark.parametrize("budget", [3, 12, 30, 120])
def test_the_token_budget_is_a_setting(monkeypatch, caplog, budget):
    """`game.max_tokens`: finish mode starts after exactly that many tokens, whatever the number, and
    the molecule is still completed without a dead end."""
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    monkeypatch.setattr(G.State, "MAX_TOKENS", budget)
    problems = Problems()
    done = walk_until_done(random.Random(3), problems, on_state=lambda st: (
        None if st.finish_asap == (len(st.tokens) > budget) else problems.add("finish mode at the wrong length", st)))
    assert not problems, str(problems)
    assert not _errors(caplog)
    assert max(len(st.tokens) for st in done) > budget      # molecules do run past the budget (to finish a ring)


@pytest.mark.parametrize("valence, max_open", [(3, 1), (3, 3), (3, 4), (4, 2)])
def test_ring_opening_valence_and_open_ring_limit_are_settings(monkeypatch, caplog, valence, max_open):
    """`game.ring_open_min_valence` and `game.max_open_rings`: no more rings open at once than the limit,
    a ring opens only on an atom with that many free valences (4: only the first atom), no dead end."""
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    monkeypatch.setattr(G.State, "RING_OPEN_MIN_VALENCE", valence)
    monkeypatch.setattr(G.State, "MAX_OPEN_RINGS", max_open)
    problems, most_open, openings = Problems(), [0], []

    def look(state):
        most_open[0] = max(most_open[0], len(state.open_cycles))
        for move in state.legal_moves():
            if move.ring and move.ring not in state.open_cycles:
                openings.append(state.nesting_open_covalence[-1])
    walk_until_done(random.Random(4), problems, on_state=look)
    assert not problems, str(problems)
    assert not _errors(caplog)
    assert openings and min(openings) >= valence
    assert 1 <= most_open[0] <= max_open
    if valence == 3:
        assert most_open[0] >= min(max_open, 3)   # the limit is really reached (4 open rings are rare), so it is what stops them


@pytest.mark.parametrize("table", [False, True])
def test_shortcut_atoms_and_the_bond_table(monkeypatch, caplog, table):
    """`game.shortcuts_use_bond_table`: off (the original generators' behaviour), U M L W are exempt from the bond whitelist and nothing but another
    shortcut can follow U or M; on (default), the whitelist sees the element they stand for (the reference parser of
    this file checks every bond), and sulfonyl / sulfinyl groups can be followed by an atom."""
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    monkeypatch.setattr(G.State, "SHORTCUTS_USE_BOND_TABLE", table)
    problems, followed = Problems(), [0]

    def look(state):
        text = "".join(state.tokens)
        followed[0] += any(a + b in text for a in "UM" for b in "CNOSF")
    done = walk_until_done(random.Random(6), problems, molecules=300, on_state=look)
    assert not problems, str(problems)
    assert not _errors(caplog)
    assert all(Chem.MolFromSmiles(st.to_smiles()) is not None for st in done)
    assert (followed[0] > 0) == table


def test_bond_allowed():
    assert bond_allowed("C", "N", 1) and bond_allowed("N", "C", 1)            # either order
    assert not bond_allowed("O", "O", 1) and bond_allowed("N", "C", 2) and not bond_allowed("O", "C", 3)
    assert bond_allowed("U", "N", 1) and bond_allowed("L", "O", 1)            # a new shortcut atom is exempt ...
    assert not bond_allowed("C", "U", 1)                                      # ... and nothing but a shortcut may follow one
    assert not bond_allowed("L", "O", 1, True) and bond_allowed("L", "C", 1, True)   # table on: Cl bonds carbon only
    assert bond_allowed("C", "U", 1, True) and bond_allowed("N", "M", 1, True) and not bond_allowed("O", "U", 1, True)


# ---------------------------------------------------------------- ring geometry (game/rings.py)

@pytest.mark.parametrize("text, digit, expected", [
    ("C1CCCC", "1", (5, 4, 1)),                 # five atoms written, single ring bond
    ("C=1CCCC", "1", (5, 4, 2)),                # `=` before the opening digit: the ring bond is double
    ("CC1C(CC(F)C", "1", (5, 4, 1)),            # atoms in closed branches are not on the chain
    ("C1CC2CCC2C", "1", (7, 3, 1)),             # 7 atoms written, 3 of them outside the inner ring 2
    ("C1CCC(F)C(O)C", "1", (6, 5, 1)),
])
def test_ring_text_stats(text, digit, expected):
    assert rings.ring_text_stats(list(text), digit) == expected


def test_the_ring_graph_extended_token_by_token_equals_the_one_built_from_scratch():
    """`State.play` extends the ring graph instead of rebuilding it; the two must be the same graph."""
    rng = random.Random(2)
    for _ in range(60):
        state = G.State.new()
        while True:
            assert state._ring_graph() == rings.ring_graph(state.tokens), "".join(state.tokens)
            moves = state.legal_moves()
            if not moves:
                break
            state.play(moves[rng.randrange(len(moves))])


def test_atom_counts_come_from_the_vocabulary_table():
    state = G.State.new()
    state.tokens = list("CUMWNO")
    assert state.atom_counts() == (2, 1, 4)       # C + W = 2 carbons, N, and O + M + 2 x U = 4 oxygens
    assert set(ATOM_COUNTS) <= set("CNOUMW")
