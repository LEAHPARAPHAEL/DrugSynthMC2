"""Is the RDKit ligand preparation of the benchmark enough? (added 2026-12-10)

    python -m evaluation.rescoring.compare_prep --dir result/docking_audit/her2_enrichment

Compares Uni-Dock `balance` + GenScore (mean of 4 models, first pose) on the 80 benchmark molecules prepared four ways
(`prepare_variants.py`) against the benchmark's own RDKit preparation (`rescoring_unidock_balance`, conformer seed 0):
`prep_rdkit_seed1` (same recipe, other conformer seed: the noise floor of the whole pipeline), `prep_rdkit_flat` (RDKit,
stereo removed), `prep_scrub` (the search's scrub.py + obabel pipeline) and `prep_scrub_flat` (the same without stereo, as
the search's molecules have none). Per variant: AUROC of binders over decoys (Uni-Dock Vina-type affinity alone, and with
GenScore) with a 95 % bootstrap interval, the paired bootstrap difference to the baseline (the same resampled molecules
for both), and the Spearman correlation of the per-molecule scores with the baseline's. For the scrub variants the
molecules whose protonation scrub changed are reported apart. Writes `<dir>/rescoring_unidock_prep_report.md` / `.json`.
"""

import argparse
import json
import os

import numpy as np

from evaluation.rescoring.compare import mean_models, per_pose, read
from evaluation.rescoring.compare_unidock import GENSCORE_MODELS, unidock_affinities
from evaluation.surrogates.compare import auroc, fmt, spearman

VARIANTS = ["rdkit_seed1", "rdkit_seed2", "rdkit_seed3", "rdkit0_dock1", "rdkit_flat", "scrub", "scrub_dock1", "scrub_dock2", "scrub_flat"]
# repeats of one preparation. NOTE: RDKit's ETKDG gives the same conformers for randomSeed 0 and 1 (checked on all 80 molecules), so
# `rdkit_seed1` is a repeat of the baseline's input ligands and the difference to it is run-to-run noise of Uni-Dock + GenScore
# (GPU); `rdkit_seed2/3` are different conformers; scrub itself ran once
GROUPS = {"RDKit, identical input ligands (conformer seed 0; seed 1 gives the same conformers), repeated runs":
          ["baseline", "rdkit_seed1", "rdkit0_dock1"],
          "RDKit, different conformers (seeds 0, 2, 3)": ["baseline", "rdkit_seed2", "rdkit_seed3"],
          "scrub + obabel (search pipeline), same ligands, Uni-Dock seeds 0-2": ["scrub", "scrub_dock1", "scrub_dock2"]}
BOOTSTRAPS = 2000


def route_scores(folder):
    """{route: {molecule index: score, higher = binder-like}} of one Uni-Dock + GenScore run."""
    aff = unidock_affinities(os.path.join(folder, "docked"))
    gs = mean_models(per_pose(os.path.join(folder, "pred_genscore.csv"), "model", "score"), GENSCORE_MODELS)
    return {"Uni-Dock Vina-type affinity, top pose": {i: v[0] for i, v in aff.items()},
            "Uni-Dock + GenScore mean of 4, top pose": {i: v[0] for i, v in gs.items()}}


def paired_difference(a, b, positive, seed=0):
    """AUROC(a) - AUROC(b) on the same molecules, bootstrap over molecules: (estimate, low, high)."""
    a, b, positive = (np.asarray(x) for x in (a, b, positive))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(BOOTSTRAPS):
        idx = rng.integers(0, len(a), len(a))
        d = auroc(a[idx], positive[idx]) - auroc(b[idx], positive[idx])
        if not np.isnan(d):
            values.append(d)
    return auroc(a, positive) - auroc(b, positive), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def interval(a, positive, seed=0):
    a, positive = np.asarray(a), np.asarray(positive)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(BOOTSTRAPS):
        idx = rng.integers(0, len(a), len(a))
        v = auroc(a[idx], positive[idx])
        if not np.isnan(v):
            values.append(v)
    return auroc(a, positive), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    molecules = read(os.path.join(args.dir, "molecules_80.csv"))
    y = {i: m["source"] == "active" for i, m in enumerate(molecules)}
    runs = {"baseline": route_scores(os.path.join(args.dir, "rescoring_unidock_balance"))}
    for v in VARIANTS:
        folder = os.path.join(args.dir, f"rescoring_unidock_prep_{v}")
        if os.path.exists(os.path.join(folder, "pred_genscore.csv")):
            runs[v] = route_scores(folder)
    base_name = next(iter(runs))
    changed = {}
    for v in ("scrub", "scrub_flat"):
        path = os.path.join(args.dir, f"prep_{v}", "changes.csv")
        if os.path.exists(path):
            changed[v] = {int(r["row"]) for r in read(path) if r["changed"] == "1"}

    summary, lines = {}, ["# Ligand preparation: RDKit (benchmark) against the search's scrub pipeline", "",
                          "80 molecules (40 ChEMBL HER2 binders, 40 matched decoys), Uni-Dock `balance`, seed 0, receptor 3PP0, first pose. "
                          "AUROC binders over decoys with a 95 % bootstrap interval; difference = this variant minus the baseline on the same "
                          "resampled molecules; rho = Spearman correlation of the per-molecule scores with the baseline's.", ""]
    for route in next(iter(runs.values())):
        lines += [f"## {route}", "", "| preparation | n | AUROC | difference to baseline | rho with baseline |", "|---|---|---|---|---|"]
        base = runs[base_name][route]
        for name, tables in runs.items():
            table = tables[route]
            idx = sorted(set(table) & set(base))
            v = np.array([table[i] for i in idx])
            b = np.array([base[i] for i in idx])
            yy = np.array([y[i] for i in idx])
            est = interval(v, yy)
            if name == base_name:
                lines.append(f"| {name} (RDKit, conformer seed 0, Uni-Dock seed 0: the benchmark's) | {len(idx)} | {fmt(est)[1:]} | - | - |")
                continue
            diff = paired_difference(v, b, yy)
            rho = spearman(v, b)
            summary.setdefault(route, {})[name] = {"n": len(idx), "auroc": est, "difference": diff, "rho": rho}
            lines.append(f"| {name} | {len(idx)} | {fmt(est)[1:]} | {fmt(diff)} | {rho:+.2f} |")
        lines.append("")
        lines += ["Repeats of one preparation (AUROC per run; the spread is the noise of the pipeline):", ""]
        for group, members in GROUPS.items():
            values = [auroc(np.array([runs[m][route][i] for i in sorted(runs[m][route])]),
                            np.array([y[i] for i in sorted(runs[m][route])])) for m in members if m in runs]
            if len(values) > 1:
                lines.append(f"- {group}: " + ", ".join(f"{v:.2f}" for v in values) +
                             f" (mean {np.mean(values):.2f}, sd {np.std(values, ddof=1):.2f}, range {min(values):.2f}-{max(values):.2f})")
                summary.setdefault(route, {})["group: " + group] = values
        lines.append("")
        for v_name, rows in changed.items():
            if v_name not in runs:
                continue
            table = runs[v_name][route]
            moved = sorted(set(table) & set(base) & rows)
            kept = sorted((set(table) & set(base)) - rows)
            for label, group in (("protonation changed", moved), ("unchanged", kept)):
                if group:
                    shift = np.array([table[i] - base[i] for i in group])
                    rho = spearman(np.array([table[i] for i in group]), np.array([base[i] for i in group]))
                    lines.append(f"- {v_name}, molecules with {label} (n = {len(group)}): mean score shift {shift.mean():+.2f} "
                                 f"(sd {shift.std():.2f}), rho with baseline {rho:+.2f}")
        lines.append("")
    out = os.path.join(args.dir, "rescoring_unidock_prep_report.md")
    open(out, "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(args.dir, "rescoring_unidock_prep_summary.json"), "w"), indent=1, default=list)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
