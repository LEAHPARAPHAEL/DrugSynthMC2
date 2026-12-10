"""Agreement of the candidate scorers on the generator's molecules (added 2026-12-09).

    python -m evaluation.rescoring.agreement --dir result/surrogates/her2_3pp0 --anchors result/docking_audit/her2_enrichment
        [--boltz <pred_boltz2.csv of the generator molecules>]

Scores of the generator molecules (`<dir>/rescoring/`: GNINA poses, GenScore, PIGNet2; `<dir>/labels_vina_her2.csv`: the
search's Vina; `<dir>/pred_balm_full.csv`: BALM) are put on one footing (higher = more binder-like) and compared:
pairwise Spearman (raw and with heavy atoms removed), top-20 % overlap (chance 0.20), and the exploitation check: the
molecules a method ranks best, and where every other method ranks them (mean rank percentile, 0.5 = unrelated, 1 = also
best). The anchors (the 40 binders + 40 decoys of `<anchors>/rescoring/`, scored by the same tools) show where the
generator's molecules sit on each method's own scale. Writes `<dir>/rescoring/agreement.md` and `agreement.json`.
"""

import argparse
import csv
import json
import os

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors

from evaluation.rescoring.compare import gnina_scores, mean_models, per_pose
from evaluation.rescoring.compare_unidock import unidock_affinities
from evaluation.surrogates.compare import bootstrap, partial_spearman, rankdata, read, spearman

GENSCORE_MODELS = ["GT_0.0_1", "GT_ft_0.5_1", "GT_ft_1.0_1", "GatedGCN_ft_0.5_1"]


def unidock_method_scores(folder, genscore_models):
    """{method: {ligand index: score}} for Uni-Dock poses (`dock_unidock.py` folder; top pose = best Vina-type affinity)."""
    out = {}
    if not os.path.isdir(os.path.join(folder, "docked")):
        return out
    out["Uni-Dock Vina-type affinity"] = {i: v[0] for i, v in unidock_affinities(os.path.join(folder, "docked")).items()}
    path = os.path.join(folder, "pred_genscore.csv")
    if os.path.exists(path):
        table = per_pose(path, "model", "score")
        have = [m for m in genscore_models if all(m in v for v in table.values())]
        if have:
            out[f"Uni-Dock + GenScore (mean of {len(have)} models)"] = {i: float(np.mean([v[m][0] for m in have])) for i, v in table.items()}
    return out


def method_scores(rescoring, genscore_models):
    """{method: {ligand index: score}} for the tools that score GNINA poses (top pose = GNINA's first)."""
    out = {}
    gn = gnina_scores(rescoring)
    out["GNINA CNN affinity"] = {i: p["CNNaffinity"][0] for i, p in gn.items()}
    out["GNINA Vina-type affinity"] = {i: -p["minimizedAffinity"][0] for i, p in gn.items()}
    path = os.path.join(rescoring, "pred_genscore.csv")
    if os.path.exists(path):
        table = per_pose(path, "model", "score")
        have = [m for m in genscore_models if all(m in v for v in table.values())]
        if have:
            out[f"GenScore (mean of {len(have)} models)"] = {i: float(np.mean([v[m][0] for m in have])) for i, v in table.items()}
    path = os.path.join(rescoring, "pred_pignet2.csv")
    if os.path.exists(path):
        ens = mean_models(per_pose(path, "model", "total", sign=-1.0), [f"pda_{k}" for k in range(4)])
        out["PIGNet2 ensemble"] = {i: float(v[0]) for i, v in ens.items()}
    return out


def by_smiles(table, molecules):
    return {molecules[i]["smiles"]: v for i, v in table.items() if i < len(molecules)}


def percentile(values):
    """Rank percentile in [0, 1], 1 = best (highest)."""
    return (rankdata(values) - 1) / max(1, len(values) - 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--anchors", required=True)
    parser.add_argument("--boltz", default=None)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--rescoring", default="rescoring", help="folder name of the GNINA / GenScore / PIGNet2 run (inside --dir and --anchors)")
    args = parser.parse_args()
    res = os.path.join(args.dir, args.rescoring)
    molecules = read(os.path.join(res, "molecules_generated.csv"))
    smiles = [m["smiles"] for m in molecules]
    size = {m["smiles"]: float(m["heavy_atoms"]) for m in molecules}

    scores = {name: by_smiles(t, molecules) for name, t in method_scores(res, GENSCORE_MODELS).items()}
    scores.update({name: by_smiles(t, molecules) for name, t in
                   unidock_method_scores(os.path.join(args.dir, "rescoring_unidock_balance"), GENSCORE_MODELS).items()})
    vina = {r["smiles"]: -float(r["raw"]) for r in read(os.path.join(args.dir, "labels_vina_her2.csv")) if float(r["raw"]) < 100}
    scores["Vina (search pipeline)"] = {s: v for s, v in vina.items() if s in size}
    balm = {r["smiles"]: float(r["pkd"]) for r in read(os.path.join(args.dir, "pred_balm_full.csv"))}
    scores["BALM pKd (zero-shot)"] = {s: balm[s] for s in smiles if s in balm}
    if args.boltz and os.path.exists(args.boltz):
        boltz = {r["smiles"]: r for r in read(args.boltz)}
        scores["Boltz-2 binder probability"] = {s: float(boltz[s]["probability"]) for s in smiles if s in boltz}
    scores["heavy atoms"] = dict(size)
    names = list(scores)

    def common(a, b):
        keys = sorted(set(scores[a]) & set(scores[b]))
        return keys, np.array([scores[a][k] for k in keys]), np.array([scores[b][k] for k in keys])

    lines = ["# Agreement of the scorers on the generator's molecules (HER2, 3PP0)", "",
             "Molecules: " + ", ".join(f"{n}: {len(scores[n])}" for n in names), "",
             "## Spearman correlation (pairwise-complete molecules; * = 95 % bootstrap interval excludes 0)", "",
             "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    summary = {"spearman": {}, "spearman_size_removed": {}, "top_overlap": {}}
    for a in names:
        row = []
        for b in names:
            if a == b:
                row.append("1")
                continue
            keys, x, y = common(a, b)
            est = bootstrap(spearman, x, y)
            row.append(f"{est[0]:+.2f}{'*' if (est[1] > 0 or est[2] < 0) else ''} (n={len(keys)})")
            summary["spearman"][f"{a} | {b}"] = est
        lines.append(f"| **{a}** | " + " | ".join(row) + " |")
    lines += ["", "## Spearman with heavy atoms removed (rank-linear residuals of both scores)", "",
              "| | " + " | ".join(n for n in names if n != "heavy atoms") + " |", "|---|" + "---|" * (len(names) - 1)]
    for a in names:
        if a == "heavy atoms":
            continue
        row = []
        for b in names:
            if b == "heavy atoms":
                continue
            if a == b:
                row.append("1")
                continue
            keys, x, y = common(a, b)
            s = np.array([size[k] for k in keys])
            est = bootstrap(lambda p, q, r: partial_spearman(p, q, r), x, y, s)
            row.append(f"{est[0]:+.2f}{'*' if (est[1] > 0 or est[2] < 0) else ''}")
            summary["spearman_size_removed"][f"{a} | {b}"] = est
        lines.append(f"| **{a}** | " + " | ".join(row) + " |")

    lines += ["", "## Exploitation check: where do the other methods rank the molecules a method likes best?", "",
              f"For each method (rows) the top {args.top} molecules by that method; cell = their mean rank percentile under the "
              "method in the column (0.5 = unrelated, 1.0 = also the best, 0 = the worst), computed among the molecules both score.", "",
              "| top by | " + " | ".join(n for n in names) + " |", "|---|" + "---|" * len(names)]
    for a in names:
        row = []
        for b in names:
            if a == b:
                row.append("-")
                continue
            keys, x, y = common(a, b)
            top = np.argsort(-x)[:args.top]
            row.append(f"{np.mean(percentile(y)[top]):.2f}")
        lines.append(f"| **{a}** | " + " | ".join(row) + " |")
    lines += ["", "## Top-20 % overlap (share of a method's top fifth that another method also puts in its top fifth; chance 0.20)", "",
              "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for a in names:
        row = []
        for b in names:
            if a == b:
                row.append("-")
                continue
            keys, x, y = common(a, b)
            k = max(1, int(round(len(keys) * 0.2)))
            overlap = len(set(np.argsort(-x)[:k]) & set(np.argsort(-y)[:k])) / k
            row.append(f"{overlap:.2f}")
            summary["top_overlap"][f"{a} | {b}"] = overlap
        lines.append(f"| **{a}** | " + " | ".join(row) + " |")

    # anchors: the benchmark binders / decoys scored by the same tools
    anchor_res = os.path.join(args.anchors, args.rescoring)
    anchors = [m for m in read(os.path.join(args.anchors, "molecules_80.csv"))]
    anchor_scores = {name: by_smiles(t, anchors) for name, t in method_scores(anchor_res, GENSCORE_MODELS).items()}
    anchor_scores.update({name: by_smiles(t, anchors) for name, t in
                          unidock_method_scores(os.path.join(args.anchors, "rescoring_unidock_balance"), GENSCORE_MODELS).items()})
    vina_a = {r["smiles"]: -float(r["raw"]) for r in read(os.path.join(args.anchors, "labels_vina_her2.csv")) if float(r["raw"]) < 100}
    anchor_scores["Vina (search pipeline)"] = vina_a
    boltz_a = os.path.join(args.anchors, "boltz2_80", "pred_boltz2.csv")
    if os.path.exists(boltz_a):
        anchor_scores["Boltz-2 binder probability"] = {r["smiles"]: float(r["probability"]) for r in read(boltz_a)}
    role = {m["smiles"]: m["source"] for m in anchors}
    lines += ["", "## Where the generator's molecules sit on each method's own scale", "",
              "Medians of the 40 known binders and 40 decoys (same tools, same poses settings) and of the generator's molecules; "
              "the shares are of the generator's molecules scoring above the median decoy / above the median binder.", "",
              "| method | median decoy | median binder | median generated | generated above median decoy | generated above median binder |",
              "|---|---|---|---|---|---|"]
    summary["anchors"] = {}
    for name in names:
        if name not in anchor_scores or name not in scores:
            continue
        dec = np.array([v for s, v in anchor_scores[name].items() if role.get(s) == "decoy"])
        act = np.array([v for s, v in anchor_scores[name].items() if role.get(s) == "active"])
        gen = np.array(list(scores[name].values()))
        row = (np.median(dec), np.median(act), np.median(gen), float(np.mean(gen > np.median(dec))), float(np.mean(gen > np.median(act))))
        summary["anchors"][name] = row
        lines.append(f"| {name} | {row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f} |")

    # distance to the known ligands
    known = [m["smiles"] for m in anchors if m["source"] == "active"]
    full = os.path.join(args.anchors, "molecules.csv")
    if os.path.exists(full):
        known = [m["smiles"] for m in read(full) if m["source"] in ("active", "weak")]

    def fp(s):
        mol = Chem.MolFromSmiles(s)
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048) if mol else None
    kf = [f for f in map(fp, known) if f is not None]
    sims = [max(DataStructs.BulkTanimotoSimilarity(f, kf)) for f in map(fp, smiles) if f is not None]
    lines += ["", f"Nearest-neighbour ECFP4 Tanimoto of the generator's molecules to the {len(kf)} known HER2 ligands of the benchmark "
                  f"(binders + weak): median {np.median(sims):.2f}, share above 0.4: {np.mean(np.array(sims) > 0.4):.2f}."]
    open(os.path.join(res, "agreement.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(res, "agreement.json"), "w"), indent=1, default=list)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
