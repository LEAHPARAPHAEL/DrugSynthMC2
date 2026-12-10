"""Uni-Dock (+ GenScore) on the HER2 binder / decoy benchmark, next to the GNINA-based and Boltz-2 results (added 2026-12-09).

    python -m evaluation.rescoring.compare_unidock --dir result/docking_audit/her2_enrichment [--modes fast,balance,detail]

Reads `<dir>/rescoring_unidock_<mode>/` (`docked/` poses with the SD property `unidock_affinity`, `pred_genscore.csv`,
`unidock_times.csv`, `genscore_times.csv`; made by `dock_unidock.py` and `score_genscore.py`) and the existing GNINA /
Boltz-2 / Vina results of `<dir>`. Every score is "higher = more binder-like", AUROC of binders over decoys with a 95 %
bootstrap interval, also with heavy atoms removed (linear residual). Tools that score poses are judged on the pose Uni-Dock
ranked first (what a pipeline would use) and on the best pose by the tool's own score (an upper bound for pose selection).
Writes `<dir>/rescoring_unidock_report.md` and `rescoring_unidock_summary.json`.
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np
from rdkit import Chem

from evaluation.rescoring.compare import gnina_scores, mean_models, per_pose, read
from evaluation.surrogates.compare import auroc, bootstrap, fmt

GENSCORE_MODELS = ["GT_0.0_1", "GT_ft_0.5_1", "GT_ft_1.0_1", "GatedGCN_ft_0.5_1"]


def unidock_affinities(docked):
    """{molecule index: [-affinity per pose]} (higher = better), poses best first as Uni-Dock writes them."""
    out = {}
    for name in os.listdir(docked):
        if name.endswith(".sdf"):
            mols = [m for m in Chem.SDMolSupplier(os.path.join(docked, name)) if m is not None]
            out[int(name[1:-4])] = [-float(m.GetProp("unidock_affinity")) for m in mols]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--modes", default="fast,balance,detail")
    parser.add_argument("--rescoring", default="rescoring", help="folder of the GNINA run used for the reference rows (inside --dir)")
    args = parser.parse_args()
    suffix = "" if args.rescoring == "rescoring" else "_" + args.rescoring
    molecules = read(os.path.join(args.dir, "molecules_80.csv"))
    index_of = {m["smiles"]: i for i, m in enumerate(molecules)}
    y = {i: m["source"] == "active" for i, m in enumerate(molecules)}
    size = {i: float(m["heavy_atoms"]) for i, m in enumerate(molecules)}

    scores, times = {}, {}
    for mode in args.modes.split(","):
        res = os.path.join(args.dir, f"rescoring_unidock_{mode}")
        aff = unidock_affinities(os.path.join(res, "docked"))
        scores[f"Uni-Dock {mode}: Vina-type affinity, top pose"] = {i: v[0] for i, v in aff.items()}
        gs = per_pose(os.path.join(res, "pred_genscore.csv"), "model", "score")
        for m in GENSCORE_MODELS:
            if all(m in v for v in gs.values()):
                scores[f"Uni-Dock {mode} + GenScore {m}, top pose"] = {i: v[m][0] for i, v in gs.items()}
        ens = mean_models(gs, GENSCORE_MODELS)
        scores[f"Uni-Dock {mode} + GenScore mean of 4, top pose"] = {i: v[0] for i, v in ens.items()}
        scores[f"Uni-Dock {mode} + GenScore mean of 4, best pose"] = {i: v.max() for i, v in ens.items()}
        for row in read(os.path.join(res, "unidock_times.csv")):
            times.setdefault(mode, {})[row["step"]] = float(row["seconds_per_molecule"])
        gt = defaultdict(list)
        for row in read(os.path.join(res, "genscore_times.csv")):
            gt[row["ligand"]].append(float(row["seconds"]))
        times[mode]["GenScore, 4 models, poses of one molecule"] = float(np.mean([sum(v) for k, v in gt.items()][1:]))
        times[mode]["poses per molecule (mean)"] = float(np.mean([len(v) for v in aff.values()]))

    # references: the same molecules scored by the GNINA route, Boltz-2 and the search's Vina
    gn_res = os.path.join(args.dir, args.rescoring)
    gn = gnina_scores(gn_res)
    scores[f"[GNINA {args.rescoring}] CNN affinity, top pose"] = {i: p["CNNaffinity"][0] for i, p in gn.items()}
    scores[f"[GNINA {args.rescoring}] Vina-type affinity, top pose"] = {i: -p["minimizedAffinity"][0] for i, p in gn.items()}
    gs = per_pose(os.path.join(gn_res, "pred_genscore.csv"), "model", "score")
    ens = mean_models(gs, GENSCORE_MODELS)
    scores[f"[GNINA {args.rescoring} poses] + GenScore mean of 4, top pose"] = {i: v[0] for i, v in ens.items()}
    boltz = os.path.join(args.dir, "boltz2_80", "pred_boltz2.csv")
    if os.path.exists(boltz):
        scores["[Boltz-2] binder probability"] = {index_of[r["smiles"]]: float(r["probability"]) for r in read(boltz)
                                                  if r["smiles"] in index_of}
    vina = os.path.join(args.dir, "labels_vina_her2.csv")
    if os.path.exists(vina):
        scores["[CPU Vina of the search] -affinity"] = {index_of[r["smiles"]]: -float(r["raw"]) for r in read(vina)
                                                        if r["smiles"] in index_of and float(r["raw"]) < 100}
    scores["[control] heavy atoms"] = dict(size)

    rows, summary = [], {}
    for name, table in scores.items():
        idx = sorted(i for i in table if np.isfinite(table[i]))
        v = np.array([table[i] for i in idx])
        yy = np.array([y[i] for i in idx])
        s = np.array([size[i] for i in idx])
        est = bootstrap(auroc, v, yy)
        est_r = bootstrap(auroc, v - np.polyval(np.polyfit(s, v, 1), s), yy)
        corr = float(np.corrcoef(s, v)[0, 1])
        summary[name] = {"n": len(idx), "auroc": est, "auroc_size_removed": est_r, "corr_size": corr}
        rows.append((name, len(idx), est, est_r, corr))
    # agreement of the Uni-Dock poses with the GNINA poses is not computed: the poses differ and nothing here needs it

    lines = ["# HER2 (3PP0): Uni-Dock + GenScore on the binder / decoy benchmark", "",
             "40 ChEMBL HER2 binders and 40 property-matched kinase decoys (the 80 molecules of the Boltz-2 and GNINA runs). Uni-Dock 1.1.0 "
             "(CUDA), Vina scoring function, the search's Vina box, receptor `her2_3pp0.pdbqt`, 9 modes requested, seed 0, "
             "one batch call for all molecules. AUROC binders over decoys (0.5 = chance), 95 % bootstrap interval.", "",
             "| score | n | AUROC | AUROC, size removed | correlation with heavy atoms |", "|---|---|---|---|---|"]
    for name, n, est, est_r, corr in rows:
        lines.append(f"| {name} | {n} | {fmt(est)[1:]} | {fmt(est_r)[1:]} | {corr:+.2f} |")
    lines += ["", "## Time per molecule (seconds, RTX 4060 + 12 cores, whole batch of 80 divided by 80)", "",
              "| mode | ligand preparation (obabel) | docking (GPU) | pose conversion | GenScore, 4 models | poses per molecule |", "|---|---|---|---|---|---|"]
    for mode, t in times.items():
        lines.append(f"| {mode} | {t['ligand preparation (obabel)']:.3f} | {t['docking (one unidock call, whole batch)']:.3f} | "
                     f"{t['pose conversion']:.3f} | {t['GenScore, 4 models, poses of one molecule']:.2f} | {t['poses per molecule (mean)']:.1f} |")
    lines += ["", "Other tools on the same machine (earlier runs): GNINA docking 17 s per molecule, CPU Vina about 57 s, Boltz-2 70-90 s."]
    out = os.path.join(args.dir, f"rescoring_unidock_report{suffix}.md")
    open(out, "w").write("\n".join(lines) + "\n")
    json.dump({"scores": summary, "times": times}, open(os.path.join(args.dir, f"rescoring_unidock_summary{suffix}.json"), "w"), indent=1, default=list)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
