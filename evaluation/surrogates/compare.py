"""Step 4: how well do the surrogates agree with the real oracles on the generator's molecules?

    python -m evaluation.surrogates.compare --dir result/surrogates [--proteins ar her2]

Reads (all in --dir): molecules.csv, labels_vina_<protein>.csv, labels_aizynthfinder.csv, pred_balm.csv, pred_deepsa.csv.
Writes report.md and summary.json.

Binding: BALM pKd against Vina affinity (-kcal/mol). Every number is next to a trivial baseline, because Vina is known to
reward size and a surrogate that only learned "bigger = better" would look fine overall: Spearman against the number of
heavy atoms, the partial rank correlation with size removed, correlations inside size terciles, and top-20 % enrichment.
Synthesizability: DeepSA's probability of "hard" as a predictor of AiZynthFinder failing to solve the molecule (AUROC), next
to the RDKit SA score, size and ring count, and the confusion matrix at DeepSA's own 0.5 threshold.
Every statistic has a bootstrap 95 % interval (molecules resampled).
"""

import argparse
import csv
import json
import os

import numpy as np


def rankdata(values):
    """Ranks starting at 1, ties get the mean rank."""
    values = np.asarray(values, float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return ranks

SIGNIFICANT = 1000.0          # a docking / synthesis score at or above this is a failure (scoring.base)
BOOTSTRAPS = 1000


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def spearman(a, b):
    if len(a) < 4 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def partial_spearman(a, b, control):
    """Rank correlation of a and b after removing the (rank) linear effect of `control` from both."""
    ra, rb, rc = (rankdata(x) for x in (a, b, control))

    def resid(y):
        slope, intercept = np.polyfit(rc, y, 1)
        return y - (slope * rc + intercept)
    return spearman(resid(ra), resid(rb))


def auroc(score, positive):
    """P(score of a random positive > score of a random negative), ties half."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def top_overlap(pred, truth, fraction=0.2):
    """Of the molecules the surrogate puts in its top `fraction`, the share the oracle also puts there (random = fraction)."""
    k = max(1, int(round(len(pred) * fraction)))
    top_p = set(np.argsort(-np.asarray(pred))[:k])
    top_t = set(np.argsort(-np.asarray(truth))[:k])
    return len(top_p & top_t) / k


def bootstrap(fn, *arrays, n=BOOTSTRAPS, seed=0):
    """(estimate, low, high) of fn(*arrays) with molecules resampled."""
    arrays = [np.asarray(a) for a in arrays]
    estimate = fn(*arrays)
    rng = np.random.default_rng(seed)
    size = len(arrays[0])
    values = []
    for _ in range(n):
        idx = rng.integers(0, size, size)
        v = fn(*[a[idx] for a in arrays])
        if not np.isnan(v):
            values.append(v)
    if len(values) < n // 2:
        return estimate, float("nan"), float("nan")
    return estimate, float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def fmt(triple):
    e, lo, hi = triple
    return f"{e:+.2f} [{lo:+.2f}, {hi:+.2f}]" if not np.isnan(lo) else f"{e:+.2f}"


def sa_score(smiles):
    from rdkit import Chem, RDConfig
    import sys
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer
    return float(sascorer.calculateScore(Chem.MolFromSmiles(smiles)))


def ring_count(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)      # (keep the molecule alive: its RingInfo is a view into it)
    return mol.GetRingInfo().NumRings()


# ------------------------------------------------------------------ binding

def binding(directory, molecules, protein, balm):
    path = os.path.join(directory, f"labels_vina_{protein}.csv")
    if not os.path.exists(path):
        return None
    meta = {m["smiles"]: m for m in molecules}
    pred = {r["smiles"]: float(r["pkd"]) for r in balm if r["protein"] == protein}
    rows = [r for r in read(path) if float(r["raw"]) < SIGNIFICANT and r["smiles"] in pred]
    failed = sum(1 for r in read(path) if float(r["raw"]) >= SIGNIFICANT)
    smiles = [r["smiles"] for r in rows]
    vina = np.array([-float(r["raw"]) for r in rows])               # higher = better binder
    balm_pkd = np.array([pred[s] for s in smiles])
    size = np.array([int(meta[s]["heavy_atoms"]) for s in smiles])
    source = np.array([meta[s]["source"] for s in smiles])
    out = {"n": len(smiles), "docking_failures": failed}
    out["vina_vs_size"] = bootstrap(spearman, vina, size)
    out["balm_vs_size"] = bootstrap(spearman, balm_pkd, size)
    out["balm_vs_vina"] = bootstrap(spearman, balm_pkd, vina)
    out["balm_vs_vina_partial_size"] = bootstrap(partial_spearman, balm_pkd, vina, size)
    out["balm_vs_ligand_efficiency"] = bootstrap(spearman, balm_pkd, vina / size)
    out["top20_overlap"] = bootstrap(top_overlap, balm_pkd, vina)
    out["by_source"] = {}
    for name in sorted(set(source)):
        m = source == name
        out["by_source"][name] = {"n": int(m.sum()), "balm_vs_vina": bootstrap(spearman, balm_pkd[m], vina[m]),
                                  "partial": bootstrap(partial_spearman, balm_pkd[m], vina[m], size[m]),
                                  "vina_vs_size": bootstrap(spearman, vina[m], size[m])}
    edges = np.quantile(size, [1 / 3, 2 / 3])
    terciles = np.digitize(size, edges)
    out["by_size_tercile"] = {}
    for t, label in enumerate(("small", "medium", "large")):
        m = terciles == t
        if m.sum() >= 15:
            out["by_size_tercile"][label] = {"n": int(m.sum()), "heavy_atoms": f"{size[m].min()}-{size[m].max()}",
                                             "balm_vs_vina": bootstrap(spearman, balm_pkd[m], vina[m])}
    return out, (smiles, vina, balm_pkd)


# ------------------------------------------------------------------ synthesizability

def synthesis(directory, molecules, deepsa):
    path = os.path.join(directory, "labels_aizynthfinder.csv")
    if not os.path.exists(path):
        return None
    meta = {m["smiles"]: m for m in molecules}
    p_hs = {r["smiles"]: float(r["p_hs"]) for r in deepsa}
    rows = [r for r in read(path) if float(r["raw"]) < SIGNIFICANT and r["smiles"] in p_hs]
    smiles = [r["smiles"] for r in rows]
    raw = np.array([float(r["raw"]) for r in rows])
    unsolved = raw >= 1.0                                           # AiZynthFinder found no route
    hs = np.array([p_hs[s] for s in smiles])
    source = np.array([meta[s]["source"] for s in smiles])
    size = np.array([int(meta[s]["heavy_atoms"]) for s in smiles], float)
    out = {"n": len(smiles), "unsolved_rate": float(unsolved.mean()), "solved": int((~unsolved).sum())}
    out["deepsa_auroc"] = bootstrap(lambda s, u: auroc(s, u), hs, unsolved)
    out["sa_score_auroc"] = bootstrap(lambda s, u: auroc(s, u), np.array([sa_score(s) for s in smiles]), unsolved)
    out["heavy_atoms_auroc"] = bootstrap(lambda s, u: auroc(s, u), size, unsolved)
    out["ring_count_auroc"] = bootstrap(lambda s, u: auroc(s, u), np.array([ring_count(s) for s in smiles], float), unsolved)
    sa = np.array([sa_score(s) for s in smiles])
    out["by_source"] = {}
    for name in sorted(set(source)):
        m = source == name
        out["by_source"][name] = {"n": int(m.sum()), "unsolved_rate": float(unsolved[m].mean()),
                                  "deepsa_auroc": bootstrap(lambda s, u: auroc(s, u), hs[m], unsolved[m]),
                                  "sa_auroc": bootstrap(lambda s, u: auroc(s, u), sa[m], unsolved[m])}
    terciles = np.digitize(size, np.quantile(size, [1 / 3, 2 / 3]))
    out["by_size_tercile"] = {}
    for t, label in enumerate(("small", "medium", "large")):
        m = terciles == t
        if m.sum() >= 30 and 0 < unsolved[m].sum() < m.sum():
            out["by_size_tercile"][label] = {"n": int(m.sum()), "heavy_atoms": f"{int(size[m].min())}-{int(size[m].max())}",
                                             "unsolved_rate": float(unsolved[m].mean()),
                                             "deepsa_auroc": bootstrap(lambda s, u: auroc(s, u), hs[m], unsolved[m]),
                                             "sa_auroc": bootstrap(lambda s, u: auroc(s, u), sa[m], unsolved[m])}
    pred_hard = hs >= 0.5
    out["confusion_at_0.5"] = {"easy_pred_solved": int((~pred_hard & ~unsolved).sum()), "easy_pred_unsolved": int((~pred_hard & unsolved).sum()),
                               "hard_pred_solved": int((pred_hard & ~unsolved).sum()), "hard_pred_unsolved": int((pred_hard & unsolved).sum())}
    out["deepsa_mean_p_hs"] = {"solved": float(hs[~unsolved].mean()) if (~unsolved).any() else float("nan"),
                               "unsolved": float(hs[unsolved].mean()) if unsolved.any() else float("nan")}
    return out


def report(summary):
    lines = ["# Surrogates versus the real oracles on generator molecules", ""]
    for protein, b in summary["binding"].items():
        lines += [f"## Binding: BALM vs Vina, `{protein}` (n = {b['n']}, {b['docking_failures']} docking failures dropped)", "",
                  "Spearman correlation, bootstrap 95 % interval; higher = BALM and Vina agree.", "",
                  f"- BALM vs Vina: **{fmt(b['balm_vs_vina'])}**",
                  f"- same, size removed (partial): **{fmt(b['balm_vs_vina_partial_size'])}**",
                  f"- baselines: Vina vs heavy atoms {fmt(b['vina_vs_size'])}; BALM vs heavy atoms {fmt(b['balm_vs_size'])}",
                  f"- BALM vs Vina per heavy atom (ligand efficiency): {fmt(b['balm_vs_ligand_efficiency'])}",
                  f"- top-20 % overlap: {fmt(b['top20_overlap'])[1:].split(' ')[0]} of BALM's top fifth is in Vina's top fifth (random = 0.20)", ""]
        lines += ["| population | n | BALM vs Vina | partial (size removed) | Vina vs size |", "|---|---|---|---|---|"]
        for name, s in b["by_source"].items():
            lines.append(f"| {name} | {s['n']} | {fmt(s['balm_vs_vina'])} | {fmt(s['partial'])} | {fmt(s['vina_vs_size'])} |")
        lines += ["", "| size tercile | n | heavy atoms | BALM vs Vina |", "|---|---|---|---|"]
        for name, s in b["by_size_tercile"].items():
            lines.append(f"| {name} | {s['n']} | {s['heavy_atoms']} | {fmt(s['balm_vs_vina'])} |")
        lines.append("")
    if "cross_protein" in summary:
        c = summary["cross_protein"]
        lines += ["## Does the score depend on the protein?", "",
                  f"- Spearman between BALM's `ar` and `her2` predictions: {c['balm']:+.2f}",
                  f"- Spearman between Vina's `ar` and `her2` affinities: {c['vina']:+.2f}", ""]
    s = summary.get("synthesis")
    if s:
        lines += [f"## Synthesizability: DeepSA vs AiZynthFinder (n = {s['n']}, {s['solved']} solved, unsolved rate {s['unsolved_rate']:.1%})", "",
                  "AUROC of each score for predicting 'AiZynthFinder found no route' (0.5 = chance, 1 = perfect).", "",
                  f"- **DeepSA p(hard): {fmt(s['deepsa_auroc'])[1:]}**", f"- RDKit SA score: {fmt(s['sa_score_auroc'])[1:]}",
                  f"- heavy atoms: {fmt(s['heavy_atoms_auroc'])[1:]}", f"- ring count: {fmt(s['ring_count_auroc'])[1:]}", "",
                  f"Mean DeepSA p(hard): solved {s['deepsa_mean_p_hs']['solved']:.2f}, unsolved {s['deepsa_mean_p_hs']['unsolved']:.2f}.", "",
                  "| population | n | unsolved rate | DeepSA AUROC | SA score AUROC |", "|---|---|---|---|---|"]
        for name, p in s["by_source"].items():
            lines.append(f"| {name} | {p['n']} | {p['unsolved_rate']:.1%} | {fmt(p['deepsa_auroc'])[1:]} | {fmt(p['sa_auroc'])[1:]} |")
        lines += ["", "| size tercile | n | heavy atoms | unsolved rate | DeepSA AUROC | SA score AUROC |", "|---|---|---|---|---|---|"]
        for name, p in s["by_size_tercile"].items():
            lines.append(f"| {name} | {p['n']} | {p['heavy_atoms']} | {p['unsolved_rate']:.1%} | {fmt(p['deepsa_auroc'])[1:]} | {fmt(p['sa_auroc'])[1:]} |")
        c = s["confusion_at_0.5"]
        lines += ["", "Confusion at DeepSA's 0.5 threshold:", "",
                  "| | AiZynthFinder solved | AiZynthFinder unsolved |", "|---|---|---|",
                  f"| DeepSA easy | {c['easy_pred_solved']} | {c['easy_pred_unsolved']} |",
                  f"| DeepSA hard | {c['hard_pred_solved']} | {c['hard_pred_unsolved']} |", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="result/surrogates")
    parser.add_argument("--proteins", nargs="+", default=["ar", "her2"])
    parser.add_argument("--balm", default="pred_balm.csv", help="BALM predictions in --dir (pred_balm_full.csv: full-length sequences)")
    parser.add_argument("--out", default="report.md")
    args = parser.parse_args()
    d = args.dir
    molecules = read(os.path.join(d, "molecules.csv"))
    summary = {"binding": {}}
    balm_path, deepsa_path = os.path.join(d, args.balm), os.path.join(d, "pred_deepsa.csv")
    vina_values = {}
    if os.path.exists(balm_path):
        balm = read(balm_path)
        for protein in args.proteins:
            result = binding(d, molecules, protein, balm)
            if result:
                summary["binding"][protein], (smiles, vina, _) = result
                vina_values[protein] = dict(zip(smiles, vina))
        if len(args.proteins) == 2 and all(p in vina_values for p in args.proteins):
            a, b = args.proteins
            common = sorted(set(vina_values[a]) & set(vina_values[b]))
            pa = {r["smiles"]: float(r["pkd"]) for r in balm if r["protein"] == a}
            pb = {r["smiles"]: float(r["pkd"]) for r in balm if r["protein"] == b}
            summary["cross_protein"] = {"balm": spearman([pa[s] for s in common], [pb[s] for s in common]),
                                        "vina": spearman([vina_values[a][s] for s in common], [vina_values[b][s] for s in common])}
    if os.path.exists(deepsa_path):
        summary["synthesis"] = synthesis(d, molecules, read(deepsa_path))
    with open(os.path.join(d, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1, default=lambda x: x if not isinstance(x, tuple) else list(x))
    text = report(summary)
    with open(os.path.join(d, args.out), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
