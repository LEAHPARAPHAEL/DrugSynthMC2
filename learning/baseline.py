"""A size baseline for a surrogate target: what the prior's own playouts score at a molecule's size.

Docking-type scores grow with the heavy-atom count (GenScore: Spearman 0.77 on the HER2 campaigns), so a model of the raw score
rewards size. With `surrogate.baseline: size` the model learns the score MINUS the baseline instead: the mean score of the
reference molecules (the buffer's round-0 playouts, drawn from the prior alone) within `window` heavy atoms, the window widened
until it holds `min_count` molecules, and continued beyond the sizes the reference covers with the slope of its linear fit.
The baseline is fixed by the round-0 molecules, so the target keeps its meaning over the rounds (the same as `gain vs prior`).
"""

import numpy as np


def heavy_atoms(smiles):
    from rdkit import Chem
    return np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles], dtype=np.int64)


class SizeBaseline:
    def __init__(self, table, slope):
        """`table`: {heavy atoms: baseline} for the sizes the reference covers; `slope`: per heavy atom beyond them."""
        self.table = {int(k): float(v) for k, v in table.items()}
        self.slope = float(slope)
        self.low, self.high = min(self.table), max(self.table)

    @classmethod
    def fit(cls, sizes, values, window=2, min_count=10):
        sizes, values = np.asarray(sizes), np.asarray(values, dtype=float)
        if len(sizes) < max(2, min_count):
            raise ValueError(f"size baseline: {len(sizes)} reference molecules, at least {max(2, min_count)} needed")
        table = {}
        for h in range(int(sizes.min()), int(sizes.max()) + 1):
            width = window
            while (np.abs(sizes - h) <= width).sum() < min_count:
                width += 1
            table[h] = values[np.abs(sizes - h) <= width].mean()
        slope = float(np.polyfit(sizes, values, 1)[0]) if len(set(sizes.tolist())) > 1 else 0.0
        return cls(table, slope)

    def __call__(self, sizes):
        sizes = np.asarray(sizes)
        clamped = np.clip(sizes, self.low, self.high)
        base = np.array([self.table[int(h)] for h in clamped])
        return base + self.slope * (sizes - clamped)

    def to_json(self):
        return {"table": {str(k): round(v, 4) for k, v in self.table.items()}, "slope": round(self.slope, 4)}

    @classmethod
    def from_json(cls, data):
        return cls(data["table"], data["slope"])


def reference_rows(rows, minimum):
    """The round-0 rows (the prior's own playouts); every row when there are fewer than `minimum` of them."""
    reference = [r for r in rows if r["source"].startswith("round0:")]
    return reference if len(reference) >= minimum else list(rows)
