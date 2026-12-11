"""What a reference set of molecules allows: the data model of the graph generator.

Everything is counted in MOLECULES (a pattern seen twice in one molecule counts once) and kept when at
least `min_count` molecules show it. Nothing about chemistry is written by hand except the bookkeeping
(atom symbols, bond codes); valences, charges and hypervalence all come from the atom environments.

An atom environment ("env") is (symbol, charge, hydrogens, neighbours): the symbol is the element, in
lower case when the atom is aromatic ('c', 'n', 'o', 's'); the neighbours are the sorted pairs
(bond code, neighbour label), bond code 1 / 2 / 3 / 4 (4 = a bond of an aromatic ring); the label of a
neighbour is its symbol, followed by its charge when it has one ('O-', 'N+'), so that the O- of a nitro
group is not the O of a sulfonate ester. The hydrogen
count is the one RDKit reports. `hkey` is the env without the hydrogen count: (symbol, charge, neighbours).

Tables derived from the whitelist of envs (see `Model.rebuild`):
  hfill[hkey] -> hydrogens      the atom may stop growing here: the most frequent hydrogen count of that
                                neighbourhood. Its presence IS the whitelist: a finished atom must have it.
  W[partial] -> weight          the lightest way to finish an atom that has these neighbours so far and
                                may still get more: its own mass, its hydrogens and the atoms that
                                finishing needs. Absent = cannot be finished (the move is illegal).
  Wh[hkey] -> weight            the same for an atom that may not get more neighbours (nothing to add).

Aromatic rings are not built atom by atom. They are UNITS taken from the data: the rings of aromatic
atoms (cyclic sequence of atom classes, e.g. benzene = c c c c c c) seen alone in >= `min_count`
molecules, and TAILS: a ring fused to an existing aromatic bond, described by the classes of the new atoms
(indole = a pyrrole tail on a benzene bond). An atom class is c (carbon that takes a substituent),
c=O / c=S (carbonyl-like carbon, the exocyclic atom belongs to the unit), n (pyridine type), nH (pyrrole
type, takes a substituent), o, s.
"""

import ast
import csv
import itertools
import json
import logging
from collections import Counter

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger(__name__)

BOND_AROMATIC = 4
H_MASS = 1.008
INF = float("inf")

# class -> (symbol, needs a double bond in the Kekule form, takes a substituent, exocyclic atom)
CLASS_INFO = {
    "c": ("c", True, True, None),
    "c=O": ("c", False, False, "O"),
    "c=S": ("c", False, False, "S"),
    "n": ("n", True, False, None),
    "nH": ("nh", False, True, None),
    "o": ("o", False, False, None),
    "s": ("s", False, False, None),
}


def atom_symbol(atom) -> str:
    """Element, in lower case when aromatic; an aromatic nitrogen with three sigma bonds (hydrogen or a
    substituent besides the ring bonds: pyrrole type) is 'nh', the pyridine type is 'n'."""
    if not atom.GetIsAromatic():
        return atom.GetSymbol()
    if atom.GetSymbol() == "N" and atom.GetDegree() + atom.GetTotalNumHs() == 3:
        return "nh"
    return atom.GetSymbol().lower()


def element_of(symbol: str) -> str:
    return "N" if symbol == "nh" else symbol.capitalize()


def bond_code(bond) -> int:
    return BOND_AROMATIC if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble())


def nlabel(symbol: str, charge: int) -> str:
    """How an atom appears in the environment of its neighbours: the symbol and, when charged, its sign ('O-', 'N+')."""
    return symbol if not charge else symbol + ("+" if charge > 0 else "-")


def hkey_of(atom) -> tuple:
    """(symbol, charge, neighbours) of an RDKit atom."""
    nbrs = tuple(sorted((bond_code(b), nlabel(atom_symbol(b.GetOtherAtom(atom)), b.GetOtherAtom(atom).GetFormalCharge()))
                        for b in atom.GetBonds()))
    return (atom_symbol(atom), atom.GetFormalCharge(), nbrs)


def mass_of(symbol: str) -> float:
    return _MASSES[element_of(symbol)]


_MASSES = {s: Chem.GetPeriodicTable().GetAtomicWeight(s) for s in ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se")}


def canonical_cycle(classes) -> tuple:
    """The smallest rotation / reflection of a cyclic sequence."""
    classes = tuple(classes)
    n = len(classes)
    options = []
    for seq in (classes, classes[::-1]):
        options += [seq[i:] + seq[:i] for i in range(n)]
    return min(options)


def canonical_tail(tail) -> tuple:
    tail = tuple(tail)
    return min(tail, tail[::-1])


def _ring_class(mol, idx, ring_set):
    """Class of a ring atom seen from its own ring (None when the atom does not fit a class)."""
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetFormalCharge():
        return None
    ring_bonds = [b for b in atom.GetBonds() if b.GetOtherAtomIdx(idx) in ring_set]
    exo = [b for b in atom.GetBonds() if b.GetOtherAtomIdx(idx) not in ring_set]
    if len(ring_bonds) != 2 or not all(b.GetIsAromatic() for b in ring_bonds):
        return None
    element = atom.GetSymbol()
    if element == "C":
        if not exo or (len(exo) == 1 and exo[0].GetBondTypeAsDouble() == 1.0):
            return "c"
        if len(exo) == 1 and exo[0].GetBondTypeAsDouble() == 2.0:
            other = exo[0].GetOtherAtom(atom)
            if other.GetDegree() == 1 and other.GetSymbol() in ("O", "S"):
                return "c=" + other.GetSymbol()
        return None
    if element == "N":
        if not exo:
            return "nH" if atom.GetTotalNumHs() else "n"
        if len(exo) == 1 and exo[0].GetBondTypeAsDouble() == 1.0:
            return "nH"
        return None
    if element in ("O", "S") and not exo:
        return element.lower()
    return None


def _is_aromatic_ring(mol, ring):
    ring_set = set(ring)
    return all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring) and all(
        b.GetIsAromatic() for b in mol.GetBonds() if b.GetBeginAtomIdx() in ring_set and b.GetEndAtomIdx() in ring_set)


def kekulizable(pi_atoms, edges) -> bool:
    """Can every atom of `pi_atoms` get exactly one double bond along `edges` (pairs of pi atoms)? A perfect
    matching of a general graph (odd rings exist), by backtracking: aromatic systems are small and their
    atoms have at most three bonds."""
    pi_atoms = list(pi_atoms)
    adjacent = {a: [] for a in pi_atoms}
    for a, b in edges:
        if a in adjacent and b in adjacent:
            adjacent[a].append(b)
            adjacent[b].append(a)
    if len(pi_atoms) % 2:
        return False
    free = set(pi_atoms)

    def solve():
        if not free:
            return True
        a = min(free, key=lambda x: sum(1 for y in adjacent[x] if y in free))     # the most constrained atom first
        free.discard(a)
        for b in adjacent[a]:
            if b in free:
                free.discard(b)
                if solve():
                    free.add(b)
                    free.add(a)
                    return True
                free.add(b)
        free.add(a)
        return False

    return solve()


def unit_kekulizable(classes) -> bool:
    n = len(classes)
    pi = [i for i, c in enumerate(classes) if CLASS_INFO[c][1]]
    return kekulizable(pi, [(i, (i + 1) % n) for i in range(n)])


class Model:
    """The counted patterns of a reference set and the tables derived from them."""

    def __init__(self, min_count: int = 3):
        self.min_count = min_count
        self.molecules = 0
        self.env_counts: Counter = Counter()        # (hkey, nH) -> molecules
        self.unit_counts: Counter = Counter()       # canonical class cycle -> molecules
        self.tail_counts: Counter = Counter()       # canonical tail -> molecules
        self.ring_count_hist: Counter = Counter()   # rings per molecule
        self.system_hist: Counter = Counter()       # rings of the biggest ring system per molecule
        self.ring_size_molecules: Counter = Counter()   # ring size -> molecules having such a ring
        self.start_counts: Counter = Counter()      # (element, charge) -> molecules with a non-aromatic atom of that type
        self.rebuild()

    # ------------------------------------------------------------------ counting

    def add_molecule(self, mol):
        self.molecules += 1
        ri = mol.GetRingInfo()
        rings = [tuple(r) for r in ri.AtomRings()]
        self.env_counts.update({(hkey_of(a), a.GetTotalNumHs()) for a in mol.GetAtoms()})
        self.start_counts.update({(a.GetSymbol(), a.GetFormalCharge()) for a in mol.GetAtoms() if not a.GetIsAromatic()})
        self.ring_count_hist[len(rings)] += 1
        self.ring_size_molecules.update({len(r) for r in rings})
        self.system_hist[_largest_system(rings)] += 1
        aromatic = [r for r in rings if _is_aromatic_ring(mol, r)]
        units, tails = set(), set()
        for ring in aromatic:
            ring_set = set(ring)
            if all(ri.NumAtomRings(i) == 1 for i in ring):
                classes = [_ring_class(mol, i, ring_set) for i in ring]
                if None not in classes:
                    units.add(canonical_cycle(classes))
        for ring, other in itertools.permutations(aromatic, 2):     # `ring` is the tail ring grown on `other`
            shared = set(ring) & set(other)
            if len(shared) != 2:
                continue
            tail = self._tail(mol, ring, shared, ri)
            if tail is not None:
                tails.add(tail)
        self.unit_counts.update(units)
        self.tail_counts.update(tails)

    @staticmethod
    def _tail(mol, ring, shared, ri):
        n = len(ring)
        positions = [i for i, a in enumerate(ring) if a in shared]
        if (positions[1] - positions[0]) % n not in (1, n - 1) or len(ring) - 2 < 1:
            return None
        start = positions[1] if (positions[1] - positions[0]) % n == 1 else positions[0]
        ordered = [ring[(start + 1 + k) % n] for k in range(n - 2)]
        ring_set = set(ring)
        bridgeheads = 0
        for a in shared:                      # fusion atoms: aromatic atoms in two rings, a plain carbon or a bridgehead nitrogen
            atom = mol.GetAtomWithIdx(a)
            if atom.GetFormalCharge() or atom.GetDegree() != 3 or ri.NumAtomRings(a) != 2:
                return None
            if atom.GetSymbol() == "N" and atom.GetTotalNumHs() == 0:       # three aromatic bonds: indolizine, pyrrolotriazine ...
                bridgeheads += 1
            elif atom.GetSymbol() != "C":
                return None
        if bridgeheads > 1:                                      # a fusion bond between two nitrogens: not supported
            return None
        if any(ri.NumAtomRings(i) != 1 for i in ordered):
            return None
        classes = [_ring_class(mol, i, ring_set) for i in ordered]
        return None if None in classes else canonical_tail(classes)

    @classmethod
    def fit(cls, smiles, min_count: int = 3) -> "Model":
        model = cls(min_count)
        for s in smiles:
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is not None:
                model.add_molecule(mol)
        model.rebuild()
        return model

    @classmethod
    def from_csv(cls, path: str, min_count: int = 3, column: str = "smiles") -> "Model":
        with open(path, newline="") as handle:
            return cls.fit((row[column] for row in csv.DictReader(handle)), min_count)

    # ------------------------------------------------------------------ derived tables

    def rebuild(self):
        """The whitelist, the finishing weights, the unit and tail catalogues, the default ring caps."""
        keep = {k: n for k, n in self.env_counts.items() if n >= self.min_count}
        best: dict = {}
        for (hkey, nh), n in keep.items():
            if hkey not in best or n > best[hkey][1]:
                best[hkey] = (nh, n)
        self.hfill = {hkey: nh for hkey, (nh, _) in best.items()}
        self.Wh = {hkey: mass_of(hkey[0]) + nh * H_MASS for hkey, nh in self.hfill.items()}
        self.types = sorted({(k[0], k[1]) for k in self.hfill if k[0][0].isupper()})   # (element, charge) of added atoms
        self.W = self._finishing_weights()
        self.starts = [t for t in self.types if (t[0], t[1], ()) in self.W]     # atoms a molecule can start from
        self._grow_memo: dict = {}
        self.units = [(c, n) for c, n in sorted(self.unit_counts.items()) if n >= self.min_count and unit_kekulizable(c)]
        self.units = [c for c, _ in self.units]
        self.tails = [t for t, n in sorted(self.tail_counts.items()) if n >= self.min_count]
        self.default_caps = self._default_caps()

    def _finishing_weights(self) -> dict:
        universe = set()
        for (symbol, charge, nbrs) in self.hfill:
            for r in range(len(nbrs) + 1):
                for combo in itertools.combinations(range(len(nbrs)), r):
                    universe.add((symbol, charge, tuple(nbrs[i] for i in combo)))
        weights = {k: self.Wh[k] for k in universe if k in self.Wh}
        additions = [(b, el, ch) for el, ch in self.types for b in (1, 2, 3)]
        changed = True
        while changed:
            changed = False
            for key in universe:
                symbol, charge, nbrs = key
                best = weights.get(key, INF)
                for b, el, ch in additions:
                    grown = (symbol, charge, tuple(sorted(nbrs + ((b, nlabel(el, ch)),))))
                    child = (el, ch, ((b, nlabel(symbol, charge)),))
                    if grown in weights and child in weights:
                        total = weights[grown] + weights[child]
                        if total < best - 1e-9:
                            best = total
                if best < weights.get(key, INF) - 1e-9:
                    weights[key] = best
                    changed = True
        return weights

    def can_take_carbon(self, key) -> bool:
        """Can an atom with this partial environment still take a carbon (single bond) and stay finishable?"""
        known = self._grow_memo.get(key)
        if known is None:
            symbol, charge, nbrs = key
            grown = (symbol, charge, tuple(sorted(nbrs + ((1, "C"),))))
            known = grown in self.W and ("C", 0, ((1, nlabel(symbol, charge)),)) in self.W
            self._grow_memo[key] = known
        return known

    def _default_caps(self) -> dict:
        """Permissive defaults: the largest value reached by >= min_count molecules."""
        def largest(hist):
            at_least = 0
            for value in sorted(hist, reverse=True):
                at_least += hist[value]
                if at_least >= self.min_count:
                    return value
            return 0
        sizes = sorted(s for s, n in self.ring_size_molecules.items() if n >= self.min_count)
        return {"max_rings": largest(self.ring_count_hist), "max_ring_system": largest(self.system_hist),
                "min_ring_size": sizes[0] if sizes else 3, "max_ring_size": sizes[-1] if sizes else 8}

    # ------------------------------------------------------------------ persistence (human readable)

    def to_json(self, path: str):
        data = {
            "min_count": self.min_count, "molecules": self.molecules,
            "envs": [[repr(k), n] for k, n in sorted(self.env_counts.items(), key=repr)],
            "units": [[list(k), n] for k, n in sorted(self.unit_counts.items())],
            "tails": [[list(k), n] for k, n in sorted(self.tail_counts.items())],
            "ring_count_hist": sorted(self.ring_count_hist.items()), "system_hist": sorted(self.system_hist.items()),
            "ring_size_molecules": sorted(self.ring_size_molecules.items()),
            "start_counts": [[list(k), n] for k, n in sorted(self.start_counts.items())],
        }
        with open(path, "w") as handle:
            json.dump(data, handle)

    @classmethod
    def from_json(cls, path: str, min_count=None) -> "Model":
        with open(path) as handle:
            data = json.load(handle)
        model = cls(min_count or data["min_count"])
        model.molecules = data["molecules"]
        model.env_counts = Counter({ast.literal_eval(k): n for k, n in data["envs"]})
        model.unit_counts = Counter({tuple(k): n for k, n in data["units"]})
        model.tail_counts = Counter({tuple(k): n for k, n in data["tails"]})
        model.ring_count_hist = Counter(dict(data["ring_count_hist"]))
        model.system_hist = Counter(dict(data["system_hist"]))
        model.ring_size_molecules = Counter(dict(data["ring_size_molecules"]))
        model.start_counts = Counter({tuple(k): n for k, n in data.get("start_counts", [])})
        model.rebuild()
        return model


def _largest_system(rings) -> int:
    """Rings in the biggest group of rings that share atoms."""
    sets = [set(r) for r in rings]
    best, seen = 0, set()
    for i in range(len(sets)):
        if i in seen:
            continue
        group, atoms, stack = {i}, set(sets[i]), [i]
        while stack:
            current = stack.pop()
            for j in range(len(sets)):
                if j not in group and sets[j] & sets[current]:
                    group.add(j)
                    stack.append(j)
        seen |= group
        best = max(best, len(group))
    return best
