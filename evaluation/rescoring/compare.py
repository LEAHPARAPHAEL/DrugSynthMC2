"""Binders vs decoys: AUROC of GNINA, GenScore and PIGNet2 next to Boltz-2 and Vina, with timings (added 2026-12-09).

    python -m evaluation.rescoring.compare --dir result/docking_audit/her2_enrichment [--boltz boltz2_80/pred_boltz2.csv]

Reads `<dir>/rescoring/` (`docked/` GNINA poses, `pred_genscore.csv`, `pred_pignet2.csv`, `*_times.csv`), `<dir>/molecules_80.csv`
(source active / decoy), `<dir>/labels_vina_her2.csv`, Boltz-2 predictions. Every score is turned into "higher = more
binder-like". The tools that score poses are judged on the pose GNINA ranked first (`top pose`, what a pipeline that docks
and rescores would use) and on the best of the poses by the tool's own score (`best pose`, an upper bound for pose
selection with that tool). Also the size-removed AUROC (residual of a linear fit on heavy atoms) and the correlation with size.
Writes `report.md`, `summary.json` and `scores.csv` in `<dir>/rescoring/`.
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

from evaluation.surrogates.compare import auroc, bootstrap, fmt


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def gnina_scores(rescoring):
    """{molecule index: {property: [value per pose]}} from the SDF properties."""
    from rdkit import Chem
    out = {}
    docked = os.path.join(rescoring, "docked")
    for name in os.listdir(docked):
        if not name.endswith(".sdf"):
            continue
        props = defaultdict(list)
        for mol in Chem.SDMolSupplier(os.path.join(docked, name), sanitize=False, removeHs=False):
            if mol is None:
                continue
            for key in ("minimizedAffinity", "CNNscore", "CNNaffinity", "CNNaffinity_variance"):
                props[key].append(float(mol.GetProp(key)))
        if props:
            out[int(name[1:-4])] = props
    return out


def per_pose(path, model_key, value_key, sign=1.0):
    """{index: {model: [score per pose, in pose order]}} from a long CSV."""
    out = defaultdict(lambda: defaultdict(dict))
    for r in read(path):
        out[int(r["ligand"][1:])][r[model_key]][int(r["pose"])] = sign * float(r[value_key])
    return {i: {m: [d[p] for p in sorted(d)] for m, d in models.items()} for i, models in out.items()}


def mean_models(table, models):
    """Ensemble: mean over the models, pose by pose (all models scored the same poses)."""
    out = {}
    for i, per_model in table.items():
        arrays = [np.array(per_model[m]) for m in models if m in per_model]
        if len(arrays) == len(models) and len({len(a) for a in arrays}) == 1:
            out[i] = np.mean(arrays, axis=0)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--boltz", default="boltz2_80/pred_boltz2.csv")
    parser.add_argument("--rescoring", default="rescoring", help="name of the folder of the GNINA / GenScore / PIGNet2 run inside --dir")
    args = parser.parse_args()
    res = os.path.join(args.dir, args.rescoring)
    molecules = read(os.path.join(args.dir, "molecules_80.csv"))
    index_of = {m["smiles"]: i for i, m in enumerate(molecules)}
    y = {i: m["source"] == "active" for i, m in enumerate(molecules)}
    size = {i: float(m["heavy_atoms"]) for i, m in enumerate(molecules)}

    scores = {}          # name -> {index: value}
    kinds = {}           # name -> "top / best pose" description group
    gn = gnina_scores(res)
    for name, key, sign in (("GNINA Vina-type affinity (-minimizedAffinity)", "minimizedAffinity", -1),
                            ("GNINA CNN pose score", "CNNscore", 1), ("GNINA CNN affinity (pKd)", "CNNaffinity", 1)):
        scores[name + ", top pose"] = {i: sign * p[key][0] for i, p in gn.items()}
        scores[name + ", best pose"] = {i: max(sign * v for v in p[key]) for i, p in gn.items()}
    scores["GNINA CNN score x affinity (CNN_VS-like), top pose"] = {i: p["CNNscore"][0] * p["CNNaffinity"][0] for i, p in gn.items()}
    gs_path = os.path.join(res, "pred_genscore.csv")
    if os.path.exists(gs_path):
        table = per_pose(gs_path, "model", "score")
        models = sorted({m for v in table.values() for m in v})
        for m in models:
            sel = {i: v[m] for i, v in table.items() if m in v}
            scores[f"GenScore {m}, top pose"] = {i: v[0] for i, v in sel.items()}
            scores[f"GenScore {m}, best pose"] = {i: max(v) for i, v in sel.items()}
    pg_path = os.path.join(res, "pred_pignet2.csv")
    if os.path.exists(pg_path):
        table = per_pose(pg_path, "model", "total", sign=-1.0)
        ens = mean_models(table, [f"pda_{k}" for k in range(4)])
        scores["PIGNet2 ensemble (-energy), top pose"] = {i: v[0] for i, v in ens.items()}
        scores["PIGNet2 ensemble (-energy), best pose"] = {i: v.max() for i, v in ens.items()}
        single = {i: v["pda_0"] for i, v in table.items() if "pda_0" in v}
        scores["PIGNet2 single model pda_0 (-energy), top pose"] = {i: v[0] for i, v in single.items()}
    boltz_path = os.path.join(args.dir, args.boltz)
    if os.path.exists(boltz_path):
        boltz = {index_of[r["smiles"]]: r for r in read(boltz_path) if r["smiles"] in index_of}
        scores["Boltz-2 binder probability"] = {i: float(r["probability"]) for i, r in boltz.items()}
        scores["Boltz-2 predicted pIC50"] = {i: float(r["pic50"]) for i, r in boltz.items()}
    vina_path = os.path.join(args.dir, "labels_vina_her2.csv")
    if os.path.exists(vina_path):
        scores["Vina (the search's docking, -affinity)"] = {index_of[r["smiles"]]: -float(r["raw"]) for r in read(vina_path)
                                                           if r["smiles"] in index_of and float(r["raw"]) < 100}
    scores["heavy atoms (control)"] = dict(size)

    rows, summary = [], {}
    for name, table in scores.items():
        idx = sorted(i for i in table if np.isfinite(table[i]))
        v = np.array([table[i] for i in idx])
        yy = np.array([y[i] for i in idx])
        s = np.array([size[i] for i in idx])
        est = bootstrap(auroc, v, yy)
        resid = v - np.polyval(np.polyfit(s, v, 1), s)
        est_r = bootstrap(auroc, resid, yy)
        corr = float(np.corrcoef(s, v)[0, 1])
        summary[name] = {"n": len(idx), "auroc": est, "auroc_size_removed": est_r, "corr_size": corr}
        rows.append((name, len(idx), est, est_r, corr))

    times = {}
    for label, file, column in (("GNINA docking + CNN rescoring (this machine, 4060 + 12 cores)", "gnina_times.csv", "seconds"),):
        p = os.path.join(res, file)
        if os.path.exists(p):
            times[label] = [float(r[column]) for r in read(p)]
    gt = os.path.join(res, "genscore_times.csv")
    if os.path.exists(gt):
        by_model = defaultdict(list)
        for r in read(gt):
            by_model[r["model"]].append(float(r["seconds"]))
        for m, vals in by_model.items():
            times[f"GenScore {m} (9 poses, graph building included)"] = vals[1:] if len(vals) > 3 else vals
    pt = os.path.join(res, "pignet2_times.csv")
    if os.path.exists(pt):
        vals = [float(r["seconds"]) for r in read(pt)]
        times["PIGNet2 4-model ensemble (9 poses: protonation, PyMOL pocket, graph, 4 nets)"] = vals[1:] if len(vals) > 3 else vals

    lines = ["# HER2 (3PP0): binders vs decoys with GNINA, GenScore and PIGNet2", "",
             f"{sum(y.values())} binders (ChEMBL HER2, pChEMBL >= 7) and {len(y) - sum(y.values())} property-matched kinase decoys; "
             "poses from GNINA (exhaustiveness 8, 9 poses; box: see `dock_gnina.py` and the run folder, `rescoring/` = Vina box + 10 A, `rescoring_auto/` = autobox around 03Q) into 3PP0. AUROC of ranking binders above "
             "decoys (0.5 = chance), 95 % bootstrap interval; 'size removed' = residual after a linear fit on heavy atoms.", "",
             "| score | n | AUROC | AUROC, size removed | correlation with heavy atoms |", "|---|---|---|---|---|"]
    for name, n, est, est_r, corr in rows:
        lines.append(f"| {name} | {n} | {fmt(est)[1:]} | {fmt(est_r)[1:]} | {corr:+.2f} |")
    lines += ["", "## Execution time per molecule (seconds; mean, median)", "", "| step | mean | median | molecules |", "|---|---|---|---|"]
    for label, vals in times.items():
        lines.append(f"| {label} | {np.mean(vals):.2f} | {np.median(vals):.2f} | {len(vals)} |")
    lines += ["| Boltz-2 (structure + affinity, same GPU; measured 2026-12-08/09) | about 70-90 | | 80 |",
              "| Vina CPU, exhaustiveness 32 (the search's docking; measured 2026-12-08) | about 57 | | |"]
    open(os.path.join(res, "report.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(res, "summary.json"), "w"), indent=1, default=list)
    with open(os.path.join(res, "scores.csv"), "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["index", "source", "heavy_atoms"] + list(scores))
        for i in range(len(molecules)):
            w.writerow([i, molecules[i]["source"], molecules[i]["heavy_atoms"]] + [scores[n].get(i, "") for n in scores])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
