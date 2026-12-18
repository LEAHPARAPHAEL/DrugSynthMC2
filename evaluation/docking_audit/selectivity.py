"""Selectivity contrast of the docking oracle (2026-12-17), from the labels of `protein_swap.py` (no docking, CPU only).

Question: if the HER2 score is replaced by HER2 minus an unrelated kinase (CDK6, AKT1), i.e. "binds HER2 better than a generic
ATP site does", (1) does the contrast separate the known HER2 binders from the decoys better than the HER2 score alone, (2) did the
campaign's loop gain anything in the contrast, (3) are there molecules among the loop's that are HER2-selective, and are they
the ones the HER2 score ranks first?

Scores of every protein are z-scored with the mean and standard deviation of the PRIOR playouts on that protein (`protein_swap.py`
set `prior`), so the proteins are on one scale; the contrast is z(HER2) - mean of z(control proteins). Utilities: higher = better.

    PYTHONPATH=. python evaluation/docking_audit/selectivity.py            # writes result/docking_swap/selectivity.md
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = os.environ.get("SWAP_OUT", "result/docking_swap")
SCORERS = ["binding_consensus", "unidock_cnn_affinity", "genscore_mean", "unidock_affinity"]
CONTROLS = {"CDK6": ["cdk6"], "AKT1": ["akt1"], "CDK6+AKT1": ["cdk6", "akt1"], "EGFR (relative)": ["egfr"], "ESR1+AR+PARP1": ["esr1", "ar", "parp1"]}


def auroc(y, x):
    from scipy.stats import rankdata

    r = rankdata(x)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def residual(x, size):
    return x - np.polyval(np.polyfit(size, x, 1), size)


def interval(y, x, rng, n=500):
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(auroc(y[i], x[i]))
    return np.percentile(out, [2.5, 97.5])


def main():
    mols = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles").set_index("smiles")
    raw = {p: pd.read_csv(os.path.join(OUT, f"{p}.csv")).set_index("smiles") for p in ["her2", "egfr", "cdk6", "akt1", "esr1", "ar", "parp1"]}
    rng = np.random.default_rng(0)
    prior = mols.index[mols.set == "prior"]

    def z(protein, scorer):
        v = raw[protein][scorer].astype(float).reindex(mols.index)
        v = -v if scorer == "unidock_affinity" else v
        ref = v.loc[prior]
        return (v - ref.mean()) / ref.std()

    lines = ["# Selectivity contrast of the docking oracle\n",
             "z-scores per protein (mean / sd of the prior playouts on that protein); contrast = z(HER2) - mean z(control proteins). Higher = better. "
             "Same labels as `protein_swap.py` (`EXPERIMENTS.md` 3.24).\n"]

    # 1. benchmark
    bench = mols[mols.set.isin(["active", "decoy"])]
    y = (bench.set == "active").astype(int).values
    size = bench.heavy_atoms.values.astype(float)
    lines += ["## 1. Does the contrast separate known HER2 binders from decoys better than the HER2 score? (80 molecules)\n",
              "AUROC [95 % interval]; in brackets after the slash: size removed. Potency = Spearman with pChEMBL among the 40 binders.\n",
              "| scorer | score | AUROC | size removed | potency (binders) |", "|---|---|---|---|---|"]
    for sc in SCORERS:
        h = z("her2", sc).loc[bench.index]
        rows = [("HER2 alone", h)] + [(f"HER2 - {name}", h - np.mean([z(p, sc).loc[bench.index] for p in ps], axis=0)) for name, ps in CONTROLS.items()]
        for name, v in rows:
            v = np.asarray(v, dtype=float)
            lo, hi = interval(y, v, rng)
            pot = spearmanr(v[y == 1], bench.pchembl.values[y == 1]).statistic
            lines.append(f"| {sc} | {name} | {auroc(y, v):.2f} [{lo:.2f}, {hi:.2f}] | {auroc(y, residual(v, size)):.2f} | {pot:.2f} |")

    # 2. generated molecules
    lines += ["\n## 2. The loop's molecules against the prior playouts\n",
              "Mean z of the HER2 score and of the contrast (HER2 - mean of CDK6 and AKT1) in each set, and the share of the set whose contrast exceeds +0.5 / +1.0 sd. "
              "Size-matched difference = optimised - prior within 5 bins of heavy atoms, in sd of the prior.\n",
              "| scorer | set | n | mean z HER2 | mean z contrast | share contrast > 0.5 | share contrast > 1.0 |", "|---|---|---|---|---|---|---|"]
    gen = mols[mols.set.isin(["prior", "optimised"])]
    edges = np.quantile(gen.heavy_atoms, np.linspace(0, 1, 6)[1:-1])
    summary = []
    for sc in SCORERS:
        h = z("her2", sc).loc[gen.index]
        c = h - np.mean([z(p, sc).loc[gen.index] for p in ["cdk6", "akt1"]], axis=0)
        for name in ["prior", "optimised"]:
            m = (gen.set == name).values
            lines.append(f"| {sc} | {name} | {m.sum()} | {h[m].mean():+.2f} | {c[m].mean():+.2f} | {(c[m] > 0.5).mean():.0%} | {(c[m] > 1.0).mean():.0%} |")
        bins = np.digitize(gen.heavy_atoms, edges)
        gains = {}
        for label, v in (("HER2", h), ("contrast", c)):
            g, w = [], []
            for b in np.unique(bins):
                a = v[(gen.set == "optimised").values & (bins == b)]
                p = v[(gen.set == "prior").values & (bins == b)]
                if len(a) >= 5 and len(p) >= 5:
                    g.append(a.mean() - p.mean())
                    w.append(min(len(a), len(p)))
            gains[label] = np.average(g, weights=w)
        summary.append((sc, gains["HER2"], gains["contrast"]))
    lines += ["\nSize-matched gain of the loop's molecules over the prior, in sd of the prior:\n", "| scorer | on HER2 | on the contrast HER2 - (CDK6, AKT1) |", "|---|---|---|"]
    lines += [f"| {sc} | {a:+.2f} | {b:+.2f} |" for sc, a, b in summary]

    # 3. selective molecules among the loop's
    opt = mols[mols.set == "optimised"]
    sc = "binding_consensus"
    h = z("her2", sc).loc[opt.index]
    c = h - np.mean([z(p, sc).loc[opt.index] for p in ["cdk6", "akt1"]], axis=0)
    top_h = set(h.sort_values(ascending=False).index[:25])
    top_c = set(pd.Series(np.asarray(c), index=opt.index).sort_values(ascending=False).index[:25])
    lines += ["\n## 3. The loop's molecules ranked by HER2 score or by selectivity (consensus, 250 molecules)\n",
              f"- Spearman of z(HER2) with the contrast: {spearmanr(h, c).statistic:.2f}; of the contrast with heavy atoms {spearmanr(c, opt.heavy_atoms).statistic:.2f} (HER2 score with heavy atoms {spearmanr(h, opt.heavy_atoms).statistic:.2f}).",
              f"- Overlap of the top 25 by HER2 score and the top 25 by contrast: {len(top_h & top_c)} molecules.",
              f"- Molecules with z(HER2) > 1 (HER2-good): {(h > 1).sum()}; of them with contrast > 0 (better on HER2 than on CDK6 / AKT1): {((h > 1) & (c > 0)).sum()}; contrast > 1: {((h > 1) & (c > 1)).sum()}.",
              f"- Mean z of the top 25 by contrast: HER2 {h.loc[list(top_c)].mean():+.2f}, CDK6 {z('cdk6', sc).loc[list(top_c)].mean():+.2f}, AKT1 {z('akt1', sc).loc[list(top_c)].mean():+.2f}, EGFR {z('egfr', sc).loc[list(top_c)].mean():+.2f}; "
              f"heavy atoms {opt.heavy_atoms.loc[list(top_c)].mean():.1f} (all optimised: {opt.heavy_atoms.mean():.1f})."]

    # 4. noise of the contrast: HER2 rerun vs the buffer label, inside the optimised set
    r = raw["her2"].binding_consensus.reindex(opt.index)
    ok = r.notna() & opt.buffer_consensus.notna()
    lines += ["\n## 4. Noise\n",
              f"Spearman of the buffer's HER2 `binding_consensus` with the rerun, optimised molecules only (a narrow range): {spearmanr(r[ok], opt.buffer_consensus[ok]).statistic:.2f} (n = {int(ok.sum())}). "
              "The other proteins were run once, so the noise of the contrast is at least that of two such labels."]
    # 5. does the selectivity of the loop's molecules replicate on proteins that did not take part in the selection?
    names = ["her2", "egfr", "cdk6", "akt1", "esr1", "ar", "parp1"]
    Z = {p: z(p, sc).loc[opt.index] for p in names}
    c1 = Z["her2"] - Z["cdk6"]
    good = Z["her2"] > 1
    sel = c1[good].sort_values(ascending=False)
    third = len(sel) // 3
    lines += ["\n## 5. Does the selectivity replicate on proteins that played no part in the selection? (consensus, the loop's 250 molecules)\n",
              "Mean z on each protein of subsets chosen with HER2 and CDK6 only. A really HER2-selective subset should stay high on EGFR (HER2's relative) and lower on the unrelated proteins.\n",
              "| subset | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]

    def row(name, idx):
        lines.append(f"| {name} | " + " | ".join(f"{Z[p].loc[idx].mean():+.2f}" for p in names) + " |")

    row("all 250", opt.index)
    row("top 40 by HER2 z", Z["her2"].sort_values(ascending=False).index[:40])
    row("top 40 by HER2 - CDK6", c1.sort_values(ascending=False).index[:40])
    row("bottom 40 by HER2 - CDK6", c1.sort_values().index[:40])
    row(f"HER2-good (z > 1), most selective third vs CDK6 (n = {third})", sel.index[:third])
    row(f"HER2-good, least selective third (n = {third})", sel.index[-third:])
    lines += [f"\nSpearman between the molecules' z on HER2 and on EGFR {spearmanr(Z['her2'], Z['egfr']).statistic:.2f}, CDK6 {spearmanr(Z['her2'], Z['cdk6']).statistic:.2f}, AKT1 {spearmanr(Z['her2'], Z['akt1']).statistic:.2f}, "
              f"ESR1 {spearmanr(Z['her2'], Z['esr1']).statistic:.2f}; EGFR with CDK6 {spearmanr(Z['egfr'], Z['cdk6']).statistic:.2f}. "
              f"Contrast HER2 - CDK6 against HER2 - AKT1: {spearmanr(c1, Z['her2'] - Z['akt1']).statistic:.2f}, against HER2 - ESR1: {spearmanr(c1, Z['her2'] - Z['esr1']).statistic:.2f}."]
    with open(os.path.join(OUT, "selectivity.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
