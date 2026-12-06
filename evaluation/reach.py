"""Can the move generator (`game.smiles_gen.State`) build a given molecule?

`can_build(smiles)` runs a constructive search on the REAL game: at every step it takes only the
legal moves that agree with the target molecule (the atom written next must be a neighbour of the
atom it attaches to, ring digits must close onto a bonded atom, ...) and backtracks when stuck. It
does not serialize the molecule first, so it does not depend on how a SMILES writer orders atoms,
and it finds the representation the game's conventions need (ring body in the forced branch, ...).

What it answers:
  built      a sequence of legal moves ends in a complete state whose molecule IS the target
  terminal   such a sequence ends in a TERMINAL state (no legal move left): only those can be
             returned by a playout, which runs until the state is terminal. A state with a free
             valence always has a legal move, so a molecule that ends in a methyl group or an OH
             is complete but never terminal
  reason     why not, when it cannot: a static reason (found without searching, certain) or
             "search-exhausted" (every sequence was tried: certain) or "search-limit" (the node
             budget ran out: undecided, so the share of buildable molecules is a lower bound)

The n-gram pruning must be off (`State.PRUNING_MOVE_TR < 0`): the question is what the RULES allow.
The molecule is accepted in any of its Kekule forms (an aromatic ring can be written in several
ways) and any starting carbon (the game always starts from a C).
"""

import random
from dataclasses import dataclass
from typing import Optional

from rdkit import Chem

from game import smiles_gen as G
from game.rules import NUMBERS, bond_allowed


@dataclass
class Reach:
    built: bool
    terminal: bool                # a TERMINAL state was reached too (False when not searched or not found)
    reason: Optional[str]         # None when built
    nodes: int = 0
    tokens: Optional[str] = None  # the token string of a solution


class Target:
    """The molecule to build as a graph (one Kekule form): elements and bond orders."""

    def __init__(self, mol, max_automorphisms: int = 512):
        mol = Chem.Mol(mol)
        if any(b.GetBondType() == Chem.BondType.AROMATIC for b in mol.GetBonds()):
            Chem.Kekulize(mol, clearAromaticFlags=True)    # (a Kekule form from kekule_forms() already has single and double bonds)
        self.mol = mol
        self.n = mol.GetNumAtoms()
        self.element = [a.GetSymbol() for a in mol.GetAtoms()]
        self.charged = any(a.GetFormalCharge() != 0 for a in mol.GetAtoms())
        self.adj = [dict() for _ in range(self.n)]       # atom -> {neighbour: bond order}
        self.edges = {}                                   # frozenset({a, b}) -> bit index
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            order = int(bond.GetBondTypeAsDouble())
            self.adj[a][b] = self.adj[b][a] = order
            self.edges[frozenset((a, b))] = len(self.edges)
        # bonds on a cycle: only these can be closed by a ring digit (a bridge bond is always a chain bond)
        self.ring_edge = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds() if b.IsInRing()}
        self.group = [self._group_token(i) for i in range(self.n)]   # None = a plain atom
        self.all_edges = (1 << len(self.edges)) - 1
        # Symmetries of the graph (elements and bond orders): one that fixes everything written so far maps a
        # continuation onto an equivalent one, so only one of the two needs to be tried.
        matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=False, maxMatches=max_automorphisms)
        self.automorphisms = [m for m in matches if any(m[i] != i for i in range(self.n))]
        self.moved = [sum(1 << i for i in range(self.n) if m[i] != i) for m in self.automorphisms]

    # ---- the shortcut tokens (U, M, L, W): an atom written together with its terminal substituents
    def _terminal_neighbours(self, i, element, order):
        return [j for j, o in self.adj[i].items() if self.element[j] == element and o == order and len(self.adj[j]) == 1]

    def _group_token(self, i) -> Optional[str]:
        element, degree = self.element[i], len(self.adj[i])
        if element == 'S' and degree == 4 and len(self._terminal_neighbours(i, 'O', 2)) == 2:
            return 'U'
        if element == 'S' and degree == 3 and len(self._terminal_neighbours(i, 'O', 2)) == 1:
            return 'M'
        if element == 'Cl' and degree == 1:
            return 'L'
        if element == 'C' and degree == 4 and len(self._terminal_neighbours(i, 'F', 1)) == 3:
            return 'W'
        return None

    def absorbed(self, i) -> list:
        """Atoms written together with atom i by its group token (not i itself)."""
        token = self.group[i]
        if token in ('U', 'M'):
            return self._terminal_neighbours(i, 'O', 2)
        if token == 'W':
            return self._terminal_neighbours(i, 'F', 1)
        return []

    # ---- symmetry
    def representatives(self, atoms, mapped: int) -> list:
        """One atom per class of `atoms` under the symmetries that fix every atom of the bitmask `mapped`."""
        atoms = sorted(atoms)
        if len(atoms) < 2 or not self.automorphisms:
            return atoms
        parent = {a: a for a in atoms}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for auto, moved in zip(self.automorphisms, self.moved):
            if moved & mapped:
                continue
            for a in atoms:
                b = auto[a]
                if b != a and b in parent:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
        return [a for a in atoms if find(a) == a]

    # ---- what can be said without searching
    def can_end_in_terminal_state(self) -> bool:
        """A terminal state has no free valence: the last atom written must be a saturated leaf (F, Cl, a CF3 carbon,
        an =O, a nitrile N). A molecule without one can be complete but never terminal."""
        for i in range(self.n):
            if self.group[i] in ('L', 'W'):
                return True
            if len(self.adj[i]) == 1:
                (neighbour, order), = self.adj[i].items()
                if self.element[i] == 'F' or (self.element[i] == 'O' and order == 2 and self.group[neighbour] not in ('U', 'M')) \
                        or (self.element[i] == 'N' and order == 3):
                    return True
        return False

    def static_reasons(self, state_cls=G.State) -> list:
        """Reasons the game can never build this molecule, found without searching. Each is certain (it follows from
        the rules alone); the list can be empty although the molecule is not buildable."""
        reasons = []
        if self.charged:
            reasons.append("charged atom (the vocabulary has no charges)")
        for element in sorted(set(self.element) - {'C', 'N', 'O', 'S', 'F', 'Cl'}):
            reasons.append(f"element {element} (not in the vocabulary)")
        if state_cls.SHORTCUTS_USE_BOND_TABLE:       # without the table the shortcut atoms bypass it: the search decides
            bad = set()
            for edge in self.edges:
                a, b = tuple(edge)
                if b in self.absorbed(a) or a in self.absorbed(b):
                    continue
                token_a, token_b = self.group[a] or self.element[a], self.group[b] or self.element[b]
                if not bond_allowed('L' if token_a == 'Cl' else token_a, 'L' if token_b == 'Cl' else token_b,
                                    self.adj[a][b], True):
                    bad.add("-".join(sorted((self.element[a], self.element[b]))) + f" order {self.adj[a][b]}")
            reasons += [f"bond {name} not in the bond table" for name in sorted(bad)]
        sizes = [len(r) for r in self.mol.GetRingInfo().AtomRings()]
        if sizes and min(sizes) < state_cls.MIN_RING_LEN:
            reasons.append(f"ring of {min(sizes)} atoms (minimum {state_cls.MIN_RING_LEN})")
        closures = self.mol.GetNumBonds() - self.n + len(Chem.GetMolFrags(self.mol))
        if closures > len(NUMBERS):
            reasons.append(f"{closures} ring closures (only {len(NUMBERS)} ring labels)")
        return reasons


def _priority(move) -> int:
    """Order in which moves are tried: the plain continuations first, branches last."""
    if move.ring != 0:
        return 0 if move.move_type == G.MoveType.CLOSE_RING else 3
    if move.atom != ' ':
        return 1
    if move.double_bond or move.triple_bond:
        return 2
    return 4 if move.close_branch else 5


class _Search:
    """Depth-first search over game states, one node per played move."""

    def __init__(self, target: Target, want_terminal: bool, rng: random.Random):
        self.t = target
        self.want_terminal = want_terminal
        self.rng = rng
        self.nodes = 0
        self.limit = 0
        self.found = None

    def run(self, root: int, node_limit: int) -> str:
        """Search from the game's start state with `root` as the first atom; 'found', 'limit' or 'dead'."""
        self.nodes, self.limit = 0, node_limit
        tracker = (1 << root, 0, (root,), (), 0)      # mapped atoms, done bonds, anchors, open rings, pending bond order
        return self._descend(G.State.new(), tracker)

    def _descend(self, state, tracker) -> str:
        mapped, done, stack, rings, pending = tracker
        t = self.t
        if mapped == (1 << t.n) - 1 and done == t.all_edges and not rings and pending == 0 and len(stack) == 1 \
                and state.is_complete() and (not self.want_terminal or state.terminal()):
            self.found = ''.join(state.tokens)
            return "found"
        if not self._viable(state, tracker):
            return "dead"
        for move, next_tracker in self._successors(state, tracker):
            if self.nodes >= self.limit:
                return "limit"
            self.nodes += 1
            child = state.clone()
            child.play(move)
            outcome = self._descend(child, next_tracker)
            if outcome != "dead":
                return outcome
        return "dead"

    def _successors(self, state, tracker):
        """(move, tracker) pairs: the LEGAL moves of the game that agree with the target. Computing the legal moves
        runs a finishability search for every rule move, which is most of the cost of a node; only the moves that
        agree with the target need it. The pairs are generated lazily; when none of them survives, the game's own
        `legal_moves()` decides (it falls back to other moves when no rule move can be finished)."""
        candidates = state._rule_moves()[0]
        self.rng.shuffle(candidates)
        candidates.sort(key=_priority)
        tried = set()
        for move in candidates:
            pairs = list(self._apply(state, move, tracker))
            if pairs and state._keeps_finishable(move):
                tried.add(id(move))
                for pair in pairs:
                    yield move, pair
        # No consistent move keeps the molecule finishable. If some other rule move does, those are the legal moves and
        # none of them agrees with the target; only when no rule move at all can be finished does the game offer its
        # finish-mode moves instead (`State._finish_moves`), and then they are tried.
        if not tried and not any(state._keeps_finishable(m) for m in candidates):
            for move in state.legal_moves():
                for pair in self._apply(state, move, tracker):
                    yield move, pair

    def _viable(self, state, tracker) -> bool:
        """Necessary conditions for the tracker to be completed. An atom that can no longer take a child must have all
        its bonds; an open ring must still be able to reach a bond to close onto."""
        mapped, done, stack, rings, pending = tracker
        t = self.t
        open_rings = {opener: order for _, (opener, order) in rings}
        anchors = set(stack)
        for u in range(t.n):
            if not mapped >> u & 1:
                continue
            for v, order in t.adj[u].items():
                if done >> t.edges[frozenset((u, v))] & 1:
                    continue
                ring_bond = frozenset((u, v)) in t.ring_edge
                if mapped >> v & 1:               # both written: only a ring closure can still make this bond
                    if not ring_bond or not ((u in open_rings and open_rings[u] == order and v in anchors)
                                             or (v in open_rings and open_rings[v] == order and u in anchors)):
                        return False
                elif u not in anchors and not (ring_bond and open_rings.get(u) == order):
                    return False                   # v is still to come but nothing can attach it to u any more
        # An atom that cannot take children any more (it left the stack) can only still be bonded by ring digits it
        # opened: one undone bond per open digit.
        for u in range(t.n):
            if mapped >> u & 1 and u not in anchors:
                undone = sum(1 for v in t.adj[u] if not done >> t.edges[frozenset((u, v))] & 1)
                if undone > sum(1 for _, (opener, _) in rings if opener == u):
                    return False
        # An open ring must be able to reach a bond to close onto. The branch forced after its opening digit cannot end
        # before the ring is closed, so the closing atom has to come from that branch (or the ones inside it).
        waiting = state.nesting_cycle_to_close
        for digit, (opener, order) in rings:
            level = waiting.index(int(digit)) if int(digit) in waiting else len(stack) - 1
            sources = stack[level:]
            reachable = self._reachable(mapped, sources)
            if not any(not (done >> t.edges[frozenset((opener, v))] & 1) and o == order
                       and frozenset((opener, v)) in t.ring_edge and (v in reachable or v in sources)
                       for v, o in t.adj[opener].items()):
                return False
        return True

    def _reachable(self, mapped, stack) -> set:
        """Unwritten atoms that can still be written: reachable from an anchor through unwritten atoms."""
        t = self.t
        seen, todo = set(), list(stack)
        while todo:
            u = todo.pop()
            for v in t.adj[u]:
                if not mapped >> v & 1 and v not in seen:
                    seen.add(v)
                    todo.append(v)
        return seen

    def _apply(self, state, move, tracker):
        """Trackers after `move`, one per way the move can agree with the target (usually 0 or 1)."""
        mapped, done, stack, rings, pending = tracker
        t = self.t
        anchor = stack[-1]
        if move.atom != ' ':
            order = pending or 1
            forced = state.open_branch_asap        # right after a ring digit opened: the next atom lies on that ring
            candidates = [y for y, bond_order in t.adj[anchor].items()
                          if not mapped >> y & 1 and bond_order == order and self._atom_matches(move.atom, y)
                          and (not forced or frozenset((anchor, y)) in t.ring_edge)]
            for y in t.representatives(candidates, mapped):
                new_mapped, new_done = mapped | 1 << y, done | 1 << t.edges[frozenset((anchor, y))]
                for z in t.absorbed(y) if move.atom in 'UMW' else ():
                    new_mapped |= 1 << z
                    new_done |= 1 << t.edges[frozenset((y, z))]
                yield (new_mapped, new_done, stack[:-1] + (y,), rings, 0)
        elif move.ring != 0:
            digit = str(move.ring)
            open_digits = {d: rest for d, rest in rings}
            if digit in open_digits:                                        # closing
                opener, order = open_digits[digit]
                edge = frozenset((anchor, opener))
                if pending == 0 and anchor != opener and t.adj[anchor].get(opener) == order \
                        and not done >> t.edges[edge] & 1:
                    yield (mapped, done | 1 << t.edges[edge], stack, tuple(r for r in rings if r[0] != digit), 0)
            elif pending in (0, 2):                                         # opening (the '=' before it is its bond order)
                yield (mapped, done, stack, rings + ((digit, (anchor, pending or 1)),), 0)
        elif move.open_branch:
            yield (mapped, done, stack + (anchor,), rings, pending)
        elif move.close_branch:
            if pending == 0 and len(stack) > 1:
                yield (mapped, done, stack[:-1], rings, 0)
        elif move.double_bond or move.triple_bond:
            if pending == 0:
                yield (mapped, done, stack, rings, 2 if move.double_bond else 3)

    def _atom_matches(self, token: str, y: int) -> bool:
        t = self.t
        if token in 'UMLW':
            return t.group[y] == token
        # a plain atom; a CF3 carbon may also be written as C followed by three F
        return t.element[y] == token and (t.group[y] is None or (t.group[y] == 'W' and token == 'C'))


def kekule_forms(smiles: str, limit: int = 16) -> list:
    """The Kekule structures of the molecule (an aromatic ring can be written in more than one way, and the
    game may only be able to write some of them)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparsable SMILES {smiles!r}")
    candidates = []
    if any(a.GetIsAromatic() for a in mol.GetAtoms()):
        try:
            candidates = [m for m in Chem.ResonanceMolSupplier(mol, Chem.KEKULE_ALL, limit) if m is not None]
        except Exception:
            candidates = []
    candidates.append(mol)
    forms, seen = [], set()
    for candidate in candidates:
        kekule = Chem.Mol(candidate)
        if any(b.GetBondType() == Chem.BondType.AROMATIC for b in kekule.GetBonds()):
            Chem.Kekulize(kekule, clearAromaticFlags=True)
        signature = tuple(b.GetBondTypeAsDouble() for b in kekule.GetBonds())
        if signature not in seen and all(o in (1.0, 2.0, 3.0) for o in signature):
            seen.add(signature)
            forms.append(kekule)
        if len(forms) >= limit:
            break
    return forms


BUDGETS = (400, 2000, 10000, 50000)      # per start (Kekule form, first atom) and round; capped by the total budget


def _search_goal(targets, want_terminal, node_limit, seed) -> tuple:
    """(found tokens or None, nodes used, limit reached). Rounds of growing budgets over every start, so a wrong
    start does not use up the whole budget before the right one is tried."""
    rng = random.Random(seed)
    used = 0
    starts = []
    for target in targets:
        roots = [i for i in target.representatives(range(target.n), 0)
                 if target.element[i] == 'C' and target.group[i] is None]
        starts += [(target, root) for root in roots]
    rng.shuffle(starts)
    undecided = starts
    for budget in BUDGETS:
        still = []
        for target, root in undecided:
            if used >= node_limit:
                return None, used, True
            search = _Search(target, want_terminal, rng)
            outcome = search.run(root, min(budget, node_limit - used))
            used += search.nodes
            if outcome == "found":
                return search.found, used, False
            if outcome == "limit":
                still.append((target, root))
        undecided = still
        if not undecided:
            return None, used, False
    return None, used, bool(undecided)


def can_build(smiles: str, node_limit: int = 30000, state_cls=G.State, kekule_limit: int = 16, seed: int = 0) -> Reach:
    """Search for a legal move sequence that builds `smiles` with the current game settings. `node_limit` is
    the budget of the search for a complete state; the search for a terminal one gets a quarter of it."""
    if state_cls.PRUNING_MOVE_TR >= 0:
        raise ValueError("switch the n-gram pruning off first (State.PRUNING_MOVE_TR = -1)")
    targets = [Target(m) for m in kekule_forms(smiles, kekule_limit)]
    reasons = targets[0].static_reasons(state_cls)
    if reasons:
        return Reach(False, False, "static: " + "; ".join(reasons))
    tokens, nodes, limited = _search_goal(targets, False, node_limit, seed)
    if tokens is None:
        return Reach(False, False, "search-limit" if limited else "search-exhausted", nodes)
    if not targets[0].can_end_in_terminal_state():
        return Reach(True, False, None, nodes, tokens)
    terminal_tokens, more, _ = _search_goal(targets, True, max(node_limit // 4, 1000), seed + 1)
    return Reach(True, terminal_tokens is not None, None, nodes + more, terminal_tokens or tokens)
