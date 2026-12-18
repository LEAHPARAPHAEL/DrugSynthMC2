"""HER2 versus a control protein on the GENERATED molecules, per scoring function (2026-12-17); CPU only, from the labels of `protein_swap.py`.

Question: the oracle separates known HER2 binders from decoys on HER2 but not on PARP1 (`EXPERIMENTS.md` 3.27). Is it also HER2-specific on the
generator's molecules, i.e. do the 250 loop molecules score higher on HER2 than on the control, and more so than the 250 prior playouts?

Everything is Uni-Dock poses (the campaign's). Per scorer (utility, higher = better): Vina-type energy of Uni-Dock (sign flipped), GNINA CNN
affinity, GenScore mean, consensus. Raw units differ between proteins, so the contrast is also taken on z-scores with the mean and sd of the
prior playouts on each protein. Tables: (1) mean raw score per set and protein; (2) benchmark: does the HER2 - control contrast separate binders
from decoys (AUROC) and is the contrast larger for binders; (3) generated molecules: mean contrast of prior and loop molecules, size-matched
gain of loop over prior on each protein and in the contrast, share of molecules scoring higher on HER2 than on the control (z), Spearman between
the proteins inside each set, and where the loop's top molecules on HER2 stand on the control.

    PYTHONPATH=. python evaluation/docking_audit/generated_selectivity.py [CONTROL]       # default parp1; writes result/docking_swap/generated_selectivity_<control>.md
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = os.environ.get("SWAP_OUT", "result/docking_swap")
SCORERS = {"vina-type energy": "unidock_affinity", "CNN affinity": "unidock_cnn_affinity", "GenScore": "genscore_mean", "consensus": "binding_consensus"}


def auroc(y, x):
    from scipy.stats import rankdata

    r = rankdata(x)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def utility(frame, column):
    return -frame[column] if column == "unidock_affinity" else frame[column]


def gain(values, is_loop, bins):
    """Size-matched mean difference loop - prior in sd of the prior (3 heavy-atom bins)."""
    frame = pd.DataFrame({"v": values, "loop": is_loop, "bin": bins}).dropna()
    gains, weights = [], []
    for _, g in frame.groupby("bin"):
        a, b = g[g.loop].v, g[~g.loop].v
        if len(a) >= 8 and len(b) >= 8:
            gains.append(a.mean() - b.mean())
            weights.append(min(len(a), len(b)))
    sd = frame[~frame.loop].v.std()
    return np.average(gains, weights=weights) / sd if gains and sd > 0 else float("nan")


def main(control):
    mols = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles").set_index("smiles")
    data = {p: pd.read_csv(os.path.join(OUT, f"{p}.csv")).drop_duplicates("smiles").set_index("smiles").reindex(mols.index) for p in ("her2", control)}
    sets = {"binders": mols.set == "active", "decoys": mols.set == "decoy", "prior": mols.set == "prior", "loop": mols.set == "optimised"}
    gen = mols.set.isin(["prior", "optimised"])
    edges = np.quantile(mols.heavy_atoms[gen], [1 / 3, 2 / 3])
    bins = pd.Series(np.digitize(mols.heavy_atoms.values, edges), index=mols.index)
    C = control.upper()
    L = [f"# HER2 against {C} on generated molecules (Uni-Dock poses)\n",
         f"250 prior playouts, 250 molecules of the loop's last rounds (HER2 oracle), 40 binders, 40 decoys. z = score minus the prior's mean, over the prior's sd, per protein; contrast = z(HER2) - z({C}). Higher = better everywhere.\n",
         f"## 1. Mean raw score per set\n", f"| scorer | set | HER2 | {C} | HER2 - {C} |", "|---|---|---|---|---|"]
    util = {name: {p: utility(data[p], col) for p in data} for name, col in SCORERS.items()}
    z, contrast = {}, {}
    for name in SCORERS:
        z[name] = {p: (util[name][p] - util[name][p][sets["prior"]].mean()) / util[name][p][sets["prior"]].std() for p in data}
        contrast[name] = z[name]["her2"] - z[name][control]
        for s, mask in sets.items():
            a, b = util[name]["her2"][mask].mean(), util[name][control][mask].mean()
            L.append(f"| {name} | {s} | {a:.2f} | {b:.2f} | {a - b:+.2f} |")
    L += ["\n## 2. Known molecules: does the contrast separate binders from decoys?\n", f"| scorer | HER2 AUROC | {C} AUROC | contrast AUROC | mean contrast binders | decoys |", "|---|---|---|---|---|---|"]
    bench = sets["binders"] | sets["decoys"]
    y = sets["binders"][bench].astype(int).values
    for name in SCORERS:
        L.append(f"| {name} | {auroc(y, util[name]['her2'][bench].values):.2f} | {auroc(y, util[name][control][bench].values):.2f} | {auroc(y, contrast[name][bench].values):.2f} | "
                 f"{contrast[name][sets['binders']].mean():+.2f} | {contrast[name][sets['decoys']].mean():+.2f} |")
    L += ["\n## 3. Generated molecules: what did the loop gain, and is it HER2-specific?\n",
          f"Gain = size-matched loop - prior, in prior sd. 'Higher on HER2' = share with contrast > 0. Spearman between the proteins inside the set. 'Top 10 % on HER2' = the loop molecules in the top tenth of the loop's own HER2 score: their mean z on HER2 and on {C}.\n",
          f"| scorer | gain HER2 | gain {C} | gain contrast | higher on HER2: prior | loop | Spearman HER2 vs {C}: prior | loop | top 10 % on HER2: z HER2 | z {C} |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name in SCORERS:
        isl = (mols.set == "optimised")[gen].values
        g = lambda v: gain(v[gen].values, isl, bins[gen].values)
        top = sets["loop"] & (util[name]["her2"] >= util[name]["her2"][sets["loop"]].quantile(0.9))
        sp = lambda m: spearmanr(util[name]["her2"][m], util[name][control][m]).statistic
        L.append(f"| {name} | {g(z[name]['her2']):+.2f} | {g(z[name][control]):+.2f} | {g(contrast[name]):+.2f} | {(contrast[name][sets['prior']] > 0).mean():.2f} | {(contrast[name][sets['loop']] > 0).mean():.2f} | "
                 f"{sp(sets['prior']):.2f} | {sp(sets['loop']):.2f} | {z[name]['her2'][top].mean():+.2f} | {z[name][control][top].mean():+.2f} |")
    L += ["\nHeavy atoms (mean): " + ", ".join(f"{s} {mols.heavy_atoms[m].mean():.1f}" for s, m in sets.items()) + ".\n"]
    path = os.path.join(OUT, f"generated_selectivity_{control}.md")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "parp1")
