"""How close are generated molecules to a reference set of drugs, and how far from copying it?

Everything here takes RDKit molecules or SMILES and returns plain numbers, so the same functions judge any
generator (the current token game now, a graph generator later):

  descriptors / compare       size, rings, lipophilicity, polarity, element ratios, functional groups: means,
                              quantiles and the Kolmogorov-Smirnov distance to the reference
  unseen_environments         share of molecules with an atom neighbourhood (element, charge, H count, bonded
                              neighbours and bond types) that the reference has fewer than `min_count` times:
                              a local-chemistry plausibility check that needs no hand-written rules
  novelty                     nearest-neighbour Tanimoto similarity (Morgan, radius 2) to the reference, next to
                              the same measure for the reference molecules among themselves (leave-one-out)
"""

import random
from collections import Counter

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# SMARTS of the functional groups whose frequency is compared (share of molecules that contain one).
GROUPS = {
    "amide": "C(=O)[NX3]",
    "sulfonamide": "S(=O)(=O)[NX3]",
    "sulfone": "[#6]S(=O)(=O)[#6]",
    "sulfoxide": "[#6][SX3](=O)[#6]",
    "carboxylic acid": "C(=O)[OX2H1]",
    "ester": "[#6]C(=O)O[#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)",
    "nitrile": "C#N",
    "alkyne": "C#C",
    "CF3": "C(F)(F)F",
    "aryl halide": "c[F,Cl]",
    "alkyl halide": "[CX4][F,Cl]",
    "ether": "[OD2]([#6])[#6]",
    "hydroxyl": "[OX2H][#6]",
    "primary amine": "[NX3H2][#6]",
    "secondary amine": "[NX3H1]([#6])[#6]",
    "tertiary amine": "[NX3H0]([#6])([#6])[#6]",
    "thioether": "[#6][SX2][#6]",
    "thiol": "[SX2H]",
    "N-N bond": "[#7]-[#7]",
    "N-O bond": "[#7]-[#8]",
    "S-S or O-O bond": "[$([#16]-[#16]),$([#8]-[#8])]",
    "cumulene": "C=C=C",
    "aromatic ring": "a",
}
_GROUP_PATTERNS = {name: Chem.MolFromSmarts(smarts) for name, smarts in GROUPS.items()}


def parse(smiles):
    """The molecule of a SMILES with aromaticity perceived, or None."""
    return Chem.MolFromSmiles(smiles) if smiles else None


def descriptors(mol) -> dict:
    """Numeric descriptors of one molecule (the group flags are 0/1)."""
    heavy = mol.GetNumHeavyAtoms()
    counts = Counter(a.GetSymbol() for a in mol.GetAtoms())
    ring_sizes = {len(r) for r in mol.GetRingInfo().AtomRings()}
    values = {
        "heavy atoms": heavy,
        "molecular weight": Descriptors.MolWt(mol),
        "logP": Crippen.MolLogP(mol),
        "H-bond donors": rdMolDescriptors.CalcNumHBD(mol),
        "H-bond acceptors": rdMolDescriptors.CalcNumHBA(mol),
        "polar surface area": rdMolDescriptors.CalcTPSA(mol),
        "rotatable bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "aromatic rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "fraction sp3 carbon": rdMolDescriptors.CalcFractionCSP3(mol),
        "fraction of atoms in rings": sum(a.IsInRing() for a in mol.GetAtoms()) / max(heavy, 1),
        "O:C ratio": counts["O"] / counts["C"] if counts["C"] else 0.0,
        "N:C ratio": counts["N"] / counts["C"] if counts["C"] else 0.0,
        "spiro atoms present": float(rdMolDescriptors.CalcNumSpiroAtoms(mol) > 0),
        "bridgehead atoms present": float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol) > 0),
    }
    for size in (3, 4, 5, 6, 7, 8):
        values[f"has {size}-ring"] = float(size in ring_sizes)
    values["has ring of 9+"] = float(any(s >= 9 for s in ring_sizes))
    for name, pattern in _GROUP_PATTERNS.items():
        values[f"group: {name}"] = float(mol.HasSubstructMatch(pattern))
    return values


def ks_distance(a, b) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between the two empirical distributions."""
    a, b = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                               - np.searchsorted(b, grid, side="right") / len(b))))


def compare(reference: list, generated: list) -> list:
    """Rows (name, reference mean, generated mean, reference p10/p50/p90, generated p10/p50/p90, KS) for every
    descriptor; `reference` and `generated` are lists of descriptor dicts."""
    rows = []
    for name in reference[0]:
        r = np.array([d[name] for d in reference], dtype=float)
        g = np.array([d[name] for d in generated], dtype=float) if generated else np.array([])
        rows.append({
            "name": name,
            "reference_mean": float(r.mean()), "generated_mean": float(g.mean()) if len(g) else float("nan"),
            "reference_p10_p50_p90": [float(x) for x in np.percentile(r, [10, 50, 90])],
            "generated_p10_p50_p90": [float(x) for x in np.percentile(g, [10, 50, 90])] if len(g) else [],
            "ks": ks_distance(r, g),
        })
    return rows


# ---------------------------------------------------------------- local chemistry

def environments(mol) -> set:
    """The atom neighbourhoods of a molecule: (element, charge, H count, sorted (bond type, neighbour element))."""
    found = set()
    for atom in mol.GetAtoms():
        neighbours = tuple(sorted((bond.GetBondTypeAsDouble(), bond.GetOtherAtom(atom).GetSymbol())
                                  for bond in atom.GetBonds()))
        found.add((atom.GetSymbol(), atom.GetFormalCharge(), atom.GetTotalNumHs(), neighbours))
    return found


def environment_counts(mols) -> Counter:
    """In how many molecules each neighbourhood occurs."""
    counts = Counter()
    for mol in mols:
        counts.update(environments(mol))
    return counts


def unseen_environments(mols, reference_counts: Counter, min_count: int) -> dict:
    """Share of `mols` with at least one neighbourhood the reference has fewer than `min_count` times, and the
    most frequent such neighbourhoods (as text)."""
    flagged, offenders = 0, Counter()
    for mol in mols:
        bad = [e for e in environments(mol) if reference_counts.get(e, 0) < min_count]
        flagged += bool(bad)
        offenders.update(bad)
    return {"share": flagged / max(len(mols), 1), "most_common": [(_describe(e), n) for e, n in offenders.most_common(8)]}


def _describe(environment) -> str:
    element, charge, hydrogens, neighbours = environment
    bonds = ",".join(f"{'-=#'[int(order) - 1] if order in (1.0, 2.0, 3.0) else '~'}{symbol}" for order, symbol in neighbours)
    return f"{element}{'+' if charge > 0 else '-' if charge < 0 else ''}[H{hydrogens}]({bonds})"


# ---------------------------------------------------------------- novelty

_FINGERPRINTS = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprints(mols) -> list:
    return [_FINGERPRINTS.GetFingerprint(m) for m in mols]


def nearest_similarity(queries: list, library: list, leave_one_out: bool = False) -> np.ndarray:
    """Highest Tanimoto similarity of every query fingerprint to the library (itself excluded when `queries` are
    library members and `leave_one_out`)."""
    best = np.zeros(len(queries))
    for i, fp in enumerate(queries):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, library))
        if leave_one_out:
            sims[i] = -1.0
        best[i] = sims.max()
    return best


def novelty_summary(similarities: np.ndarray) -> dict:
    return {
        "mean": float(similarities.mean()), "median": float(np.median(similarities)),
        "share >= 0.9": float((similarities >= 0.9).mean()), "share >= 0.7": float((similarities >= 0.7).mean()),
        "share < 0.4": float((similarities < 0.4).mean()),
    }


def sample(items: list, count, seed: int) -> list:
    """`count` items without replacement (all of them when `count` is None or too large), reproducibly."""
    if count is None or count >= len(items):
        return list(items)
    return random.Random(seed).sample(items, count)
