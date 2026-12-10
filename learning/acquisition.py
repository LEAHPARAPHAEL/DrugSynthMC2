"""Which unlabelled molecules the oracles label next (pure function, no I/O).

Three slices, each takes from what the previous ones left: `top` (best predicted reward: where the search will go, so
where the model must be right), `uncertain` (largest ensemble spread: where the model knows least) and `random` (uniform:
the only unbiased test of the model, the others are selected by the model itself).
"""

import numpy as np

SLICES = ("top", "uncertain", "random")


def select(utility, std, budget, rng):
    """Indices to label, as {slice name: [index, ...]}. `utility` = predicted reward (higher = better), `std` = ensemble
    spread, `budget` = {slice: count}, `rng` = numpy Generator. Slices shrink when too few molecules are left."""
    utility, std = np.asarray(utility, float), np.asarray(std, float)
    left = np.ones(len(utility), bool)
    chosen = {}
    for name in SLICES:
        available = np.flatnonzero(left)
        count = min(int(budget.get(name, 0)), len(available))
        if name == "top":
            picked = available[np.argsort(-utility[available], kind="stable")[:count]]
        elif name == "uncertain":
            picked = available[np.argsort(-std[available], kind="stable")[:count]]
        else:
            picked = rng.choice(available, size=count, replace=False) if count else available[:0]
        left[picked] = False
        chosen[name] = [int(i) for i in picked]
    return chosen
