"""Can the graph generator (graphgame.GraphState) build a given molecule? The question behind "no unjustified
exclusion": every molecule that is NOT reachable is listed with the rule that refuses it.

The construction is deterministic once the first atom is chosen: breadth-first from that atom, at each focus
atom the missing target neighbours are added (an unmapped neighbour becomes a new atom, an aromatic one a
unit or a fused tail), the bonds to atoms that already exist are closed, then `advance`; at the end `stop`.
Each wanted move is looked up in `legal_moves()` of the real state; the first move that is not legal is the
reason of the failure, explained from the tables (an atom environment that is not whitelisted, a ring size
cap, the weight bounds, ...). Several first atoms are tried (one per symmetry class of aliphatic carbons, then, with `first_atom: any`, of other
non-aromatic atoms).

Static reasons are checked first, without building: an atom environment (or its hydrogen count) that is not
in the whitelist, a ring outside the caps, a weight outside the bounds.
"""

import logging
from collections import Counter

from rdkit import Chem

from graphgame.model import BOND_AROMATIC, CLASS_INFO, _ring_class, hkey_of, nlabel
from graphgame.state import GraphState, Move

logger = logging.getLogger(__name__)


BRIDGEHEAD = "N*"      # placeholder class of a fusion nitrogen in `_build_classes`


def _class_matches(unit_class, wanted) -> bool:
    return unit_class == wanted or (wanted == BRIDGEHEAD and unit_class in ("n", "nH"))


class Unreachable(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def describe_env(hkey, nh=None) -> str:
    symbol, charge, nbrs = hkey
    bonds = ",".join(f"{'-=#~'[code - 1]}{sym}" for code, sym in nbrs)
    return f"{symbol}{'+' if charge > 0 else '-' if charge < 0 else ''}{'' if nh is None else f'[H{nh}]'}({bonds})"


def static_reasons(mol, cls=GraphState) -> list:
    """Reasons found without building (a molecule can have several)."""
    model, cfg, caps = cls.MODEL, cls.CFG, cls.CAPS
    reasons = []
    weight = sum(a.GetMass() for a in mol.GetAtoms()) + sum(a.GetTotalNumHs() for a in mol.GetAtoms()) * 1.008
    if weight < cfg.min_mol_weight:
        reasons.append("molecular weight below the minimum")
    if weight > cfg.max_mol_weight:
        reasons.append("molecular weight above the maximum")
    for atom in mol.GetAtoms():
        key = hkey_of(atom)
        if key not in model.hfill:
            reasons.append(f"atom environment not in the whitelist: {describe_env(key, atom.GetTotalNumHs())}")
        elif model.hfill[key] != atom.GetTotalNumHs():
            reasons.append(f"hydrogen count differs from the whitelist's: {describe_env(key, atom.GetTotalNumHs())}")
    rings = [tuple(r) for r in mol.GetRingInfo().AtomRings()]
    if len(rings) > caps["max_rings"]:
        reasons.append("more rings than max_rings")
    for ring in rings:
        if not caps["min_ring_size"] <= len(ring) <= caps["max_ring_size"]:
            reasons.append(f"ring of {len(ring)} atoms outside the ring size caps")
    return reasons


def _build_classes(mol, ring):
    """Classes of the atoms of an aromatic ring in ring order, fusion atoms (an aromatic bond leaving the ring)
    being plain 'c'; None when an atom fits no class (reason second)."""
    ring_set = set(ring)
    classes = []
    for idx in ring:
        atom = mol.GetAtomWithIdx(idx)
        leaving = [b for b in atom.GetBonds() if b.GetOtherAtomIdx(idx) not in ring_set and b.GetIsAromatic()]
        if leaving:
            if atom.GetFormalCharge() or atom.GetDegree() != 3 or len(leaving) != 1:
                return None, "aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system)"
            if atom.GetSymbol() == "C":
                classes.append("c")
            elif atom.GetSymbol() == "N" and atom.GetTotalNumHs() == 0:
                classes.append(BRIDGEHEAD)         # a ring nitrogen that a fused ring makes a bridgehead (unit class n or nH)
            else:
                return None, "aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system)"
            continue
        cls = _ring_class(mol, idx, ring_set)
        if cls is None:
            return None, f"aromatic ring atom outside the classes of the catalogue ({atom.GetSymbol()} with {atom.GetDegree()} bonds, charge {atom.GetFormalCharge()})"
        classes.append(cls)
    return classes, None


class _Construction:
    def __init__(self, mol, cls, observer=None):
        self.mol, self.cls, self.observer = mol, cls, observer      # observer(state, move, legal_moves) before every move
        self.rings = [tuple(r) for r in mol.GetRingInfo().AtomRings()]
        self.aromatic_rings = [r for r in self.rings if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)
                               and all(b.GetIsAromatic() for b in mol.GetBonds()
                                       if b.GetBeginAtomIdx() in r and b.GetEndAtomIdx() in r)]

    def run(self, root):
        mol = self.mol
        state = self.cls.new()
        if not state.el:                                    # first_atom "any": the first move chooses the atom
            atom = mol.GetAtomWithIdx(root)
            self._play(state, Move("start", atom.GetSymbol(), atom.GetFormalCharge(), 0), f"first atom {atom.GetSymbol()}")
        self.state, self.gen2t, self.t2gen = state, [root], {root: 0}
        for _ in range(4 * mol.GetNumAtoms() + 10):
            if state.focus >= len(state.el):
                self._play(state, Move("stop", 0, 0, 0), "the final STOP")
                return state
            self._grow_focus()
            self._play(state, Move("advance", 0, 0, 0), "advance")
        raise Unreachable("construction did not end")

    # ------------------------------------------------------------------ one focus atom

    def _grow_focus(self):
        state, mol = self.state, self.mol
        f = state.focus
        tf = self.gen2t[f]
        progress = True
        while progress:
            progress = False
            bonded = {self.gen2t[j] for j, _ in state.nbrs[f]}
            for bond in sorted(mol.GetAtomWithIdx(tf).GetBonds(), key=lambda b: b.GetOtherAtomIdx(tf)):
                tn = bond.GetOtherAtomIdx(tf)
                if tn in bonded:
                    continue
                if tn in self.t2gen:
                    self._close(f, tn, bond)
                else:
                    self._add(f, tf, tn, bond)
                progress = True
                break

    def _close(self, f, tn, bond):
        if bond.GetIsAromatic():
            raise Unreachable("aromatic ring bond between two existing atoms (ring not built as a unit or tail)")
        move = Move("close", self.t2gen[tn], int(bond.GetBondTypeAsDouble()), 0)
        self._play(self.state, move, f"ring closure to atom {self.mol.GetAtomWithIdx(tn).GetSymbol()}")

    def _add(self, f, tf, tn, bond):
        state, mol = self.state, self.mol
        atom = mol.GetAtomWithIdx(tn)
        if not atom.GetIsAromatic():
            move = Move("atom", atom.GetSymbol(), atom.GetFormalCharge(), int(bond.GetBondTypeAsDouble()))
            self._play(state, move, f"atom {atom.GetSymbol()}")
            self._map(len(state.el) - 1, tn)
            return
        if bond.GetIsAromatic():
            self._fuse(f, tf, tn)
        else:
            self._unit(f, tn)

    def _map(self, gen, target):
        while len(self.gen2t) <= gen:
            self.gen2t.append(None)
        self.gen2t[gen] = target
        self.t2gen[target] = gen

    # ------------------------------------------------------------------ aromatic rings

    def _unit(self, f, tn):
        state, mol = self.state, self.mol
        last = None
        for ring in self.aromatic_rings:
            if tn not in ring or any(i in self.t2gen for i in ring):
                continue
            classes, why = _build_classes(mol, ring)
            if classes is None:
                last = why
                continue
            n, start = len(ring), ring.index(tn)
            for index, unit in enumerate(state.UNITS):
                if len(unit.classes) != n:
                    continue
                for p in unit.positions:
                    for direction in (1, -1):
                        if all(_class_matches(unit.classes[(p + k) % n], classes[(start + direction * k) % n]) for k in range(n)):
                            order = [ring[(start + direction * k) % n] for k in range(n)]
                            self._play(state, Move("unit", index, p, 0), f"aromatic unit {''.join(c[0] for c in unit.classes)}")
                            base = len(state.el) - n - sum(1 for q in range(n) if unit.exo[(p + q) % n])
                            for k in range(n):
                                self._map(base + k, order[k])
                            exo = base + n
                            for k in range(n):
                                if unit.exo[(p + k) % n]:
                                    target_exo = next(b.GetOtherAtomIdx(order[k]) for b in mol.GetAtomWithIdx(order[k]).GetBonds()
                                                      if b.GetOtherAtomIdx(order[k]) not in ring)
                                    self._map(exo, target_exo)
                                    exo += 1
                            return
            last = f"no aromatic unit of the catalogue for the ring {classes} (seen in < min_count molecules, or unusable)"
        raise Unreachable(last or "aromatic atom without an aromatic ring that can be built as a unit")

    def _fuse(self, f, tf, tn):
        state, mol = self.state, self.mol
        last = None
        for ring in self.aromatic_rings:
            if tf not in ring or tn not in ring:
                continue
            mapped = [i for i in ring if i in self.t2gen]
            if len(mapped) != 2 or tf not in mapped:
                last = f"aromatic ring would be fused on {len(mapped)} existing atoms (peri-fusion or ring closed by other means)"
                continue
            g_target = next(i for i in mapped if i != tf)
            n, start = len(ring), ring.index(tf)
            direction = 1 if ring[(start + 1) % n] == tn else -1
            tail = [ring[(start + direction * k) % n] for k in range(1, n - 1)]
            if ring[(start + direction * (n - 1)) % n] != g_target:
                last = "the shared atoms of the fused ring are not adjacent"
                continue
            classes, why = _build_classes(mol, ring)
            if classes is None:
                last = why
                continue
            tail_classes = tuple(classes[ring.index(i)] for i in tail)
            if BRIDGEHEAD in tail_classes:
                last = "aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system)"
                continue
            self._play(state, Move("fuse", tail_classes, f, self.t2gen[g_target]), f"fused ring tail {''.join(c[0] for c in tail_classes)}")
            base = len(state.el) - len(tail) - sum(1 for c in tail_classes if CLASS_INFO[c][3])
            for k, t in enumerate(tail):
                self._map(base + k, t)
            exo = base + len(tail)
            for k, t in enumerate(tail):
                if CLASS_INFO[tail_classes[k]][3]:
                    target_exo = next(b.GetOtherAtomIdx(t) for b in mol.GetAtomWithIdx(t).GetBonds() if b.GetOtherAtomIdx(t) not in ring)
                    self._map(exo, target_exo)
                    exo += 1
            return
        raise Unreachable(last or "aromatic neighbour that no ring can fuse")

    # ------------------------------------------------------------------ playing a wanted move

    def _play(self, state, move, what):
        legal = state.legal_moves()
        if move not in legal:
            raise Unreachable(self._explain(state, move, what))
        if self.observer is not None:
            self.observer(state, move, legal)
        state.play(move)

    def _explain(self, state, move, what) -> str:
        """Why the move is not legal, from the tables."""
        model, cls = state.MODEL, state.__class__
        f = state.focus
        if move.kind == "atom":
            kf = state._key(f, ((move.c, nlabel(move.a, move.b)),))
            child = (move.a, move.b, ((move.c, state._label(f)),))
            if kf not in model.W:
                return f"{what}: the focus atom {describe_env(state._key(f))} may not get this neighbour (no whitelisted environment with it)"
            if child not in model.W:
                return f"{what}: the new atom's environment {describe_env(child)} cannot be finished"
        if move.kind == "start":
            return f"{what}: a molecule cannot start from {move.a} here (its bare environment cannot be finished within the weight bounds)"
        if move.kind == "close":
            tree = state._paths_from(f)
            size = tree[move.a][0] + 1 if move.a in tree else None
            if size is None or not cls.CAPS["min_ring_size"] <= size <= cls.CAPS["max_ring_size"]:
                return f"{what}: ring of {size or '> max'} atoms outside the ring size caps"
            if len(state.rings) + 1 > cls.CAPS["max_rings"]:
                return f"{what}: more than max_rings"
            if not state._ring_ok(size, state._path(tree, move.a)):
                return f"{what}: ring system larger than max_ring_system"
            if size < cls.CFG.aromatic_bridge_min_ring and state._bridges_an_aromatic_ring(
                    state._path(tree, move.a), [r for r in state.rings if all(state.el[i].islower() for i in r)]):
                return f"{what}: a ring of {size} atoms would run across an aromatic ring (under aromatic_bridge_min_ring)"
            if 3 in state._path_bonds(tree, move.a) and size < 8:
                return f"{what}: triple bond in a ring under 8 atoms"
            return f"{what}: environments of the closing atoms not allowed ({describe_env(state._key(f))} / {describe_env(state._key(move.a))})"
        if move.kind == "fuse":
            from graphgame.model import canonical_tail
            if canonical_tail(move.a) not in model.tails:
                return f"{what}: this fused ring tail ({','.join(move.a)}) is in fewer than min_count molecules"
            return f"{what}: not legal here (aromatic system not kekulizable, weight bound, ring caps or environments of the fusion atoms)"
        if move.kind == "advance":
            return f"advance: the focus atom {describe_env(state._key(f))} is not finished (no whitelisted hydrogen count)"
        if move.kind == "stop":
            return "stop: " + ("molecular weight below the minimum" if (state.mol_weight() or 0) < cls.CFG.min_mol_weight else "an atom is not finished")
        return f"{what}: not legal here (weight bound, ring caps, kekulization or environment of the attachment)"


def can_build(smiles, state_cls=GraphState, max_roots=6, max_other_roots=3) -> tuple:
    """(built, reason): `built` when the real state reproduces the molecule exactly."""
    built, reason, _ = build(smiles, state_cls, max_roots, max_other_roots=max_other_roots)
    return built, reason


def build(smiles, state_cls=GraphState, max_roots=6, observe=None, max_other_roots=3) -> tuple:
    """(built, reason, events): like `can_build`; `observe(state, move, legal_moves)` is called before each move of
    the successful construction (the events it returned are collected, a failed root leaves nothing behind)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "unparsable", []
    reasons = static_reasons(mol, state_cls)
    if reasons:
        return False, reasons[0], []
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    carbons, others, seen = [], [], set()
    for atom in mol.GetAtoms():
        if not atom.GetIsAromatic() and ranks[atom.GetIdx()] not in seen:
            seen.add(ranks[atom.GetIdx()])
            (carbons if atom.GetSymbol() == "C" else others).append(atom.GetIdx())
    if state_cls.CFG.first_atom == "carbon":
        roots = carbons[:max_roots]
        if not roots:
            return False, "no aliphatic carbon to start from (the first atom of the generator is a carbon)", []
    else:                                                  # carbon roots first (the same constructions as with first_atom carbon)
        roots = carbons[:max_roots] + others[:max_other_roots]
        if not roots:
            return False, "no non-aromatic atom to start from (every atom is aromatic: the generator starts from an atom, not a ring)", []
    failures = Counter()
    target_key = Chem.MolToInchiKey(mol).split("-")[0]
    for root in roots:
        events = []
        observer = (lambda st, mv, legal: events.append(observe(st, mv, legal))) if observe else None
        try:
            state = _Construction(mol, state_cls, observer).run(root)
        except Unreachable as error:
            failures[error.reason] += 1
            continue
        built = Chem.MolFromSmiles(state.to_smiles())
        if built is not None and Chem.MolToInchiKey(built).split("-")[0] == target_key:
            return True, "", events
        failures["built a different molecule"] += 1
    return False, failures.most_common(1)[0][0], []


def generalize(reason: str) -> str:
    """Group the reasons of the report: drop the details after the first colon of environment reasons."""
    if reason.startswith(("atom environment not in the whitelist", "hydrogen count differs")):
        return reason
    return reason
