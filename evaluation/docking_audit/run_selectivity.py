"""Are the molecules of two campaign runs HER2-specific? Relabel them on HER2, PARP1 and CDK6 with the campaign's Uni-Dock chain (2026-12-17).

Built for the GenScore-only run (`campaign_sample_gnrpa_g`) against run B (`campaign_sample_gnrpa_vq`), whose molecules were never tested on a control
protein (`EXPERIMENTS.md` 3.27 point 4 used the older `campaign_sample_net4`). Same chain as `protein_swap.py` (Uni-Dock poses, GNINA CNN, GenScore;
`configs/campaign_sample_net4.yml`), so the scores are comparable with the swap's.

Sets (`select`, `molecules.csv`): `prior` = round-0 bootstrap molecules of both runs (random playouts of the same prior), and per run the loop's molecules of
the LAST 3 rounds: `<run>_top` (the surrogate's favourites, slice `top`) and `<run>_random` (the unbiased slice).

    SWAP_OUT=result/docking_swap_runs PYTHONPATH=. python evaluation/docking_audit/run_selectivity.py select [RUN_A RUN_B] [--n 120]
    SWAP_OUT=result/docking_swap_runs PYTHONPATH=. python evaluation/docking_audit/protein_swap.py run her2 parp1 cdk6     # GPU alone, resumable
    SWAP_OUT=result/docking_swap_runs PYTHONPATH=. python evaluation/docking_audit/run_selectivity.py report [CONTROL ...]     # CPU; default parp1 cdk6

`report` writes `$SWAP_OUT/run_selectivity.md`: per run and slice the size-matched gain over the prior (3 heavy-atom bins, in sd of the prior) on HER2 and
on each control, the gain of the contrast z(HER2) - z(control), the share of molecules scoring higher on HER2 than on the control, and the Spearman
between the proteins inside the set; for the consensus and its three parts.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, ".")
from evaluation.docking_audit.generated_selectivity import SCORERS, utility                       # noqa: E402

OUT = os.environ.get("SWAP_OUT", "result/docking_swap_runs")
RUNS = ("campaign_sample_gnrpa_g", "campaign_sample_gnrpa_vq")


def select(run_a=RUNS[0], run_b=RUNS[1], n=120, seed=0):
    from learning.buffer import Buffer
    from rdkit import Chem

    rng = np.random.default_rng(seed)
    os.makedirs(OUT, exist_ok=True)
    frames = []
    for run in (run_a, run_b):
        rows = Buffer(os.path.join("data/buffers/her2", run)).rows()
        last = max(r["round"] for r in rows)

        def pick(name, wanted):
            chosen = [r for r in rows if wanted(r)]
            chosen = [chosen[i] for i in rng.permutation(len(chosen))[:n]]
            frames.append(pd.DataFrame({"smiles": [r["smiles"] for r in chosen], "set": name, "run": run}))

        pick("prior", lambda r: r["round"] == 0)
        for sl in ("top", "random"):
            pick(f"{run}_{sl}", lambda r, sl=sl: r["round"] > last - 3 and (r.get("meta") or {}).get("slice") == sl)
    table = pd.concat(frames, ignore_index=True)
    table["heavy_atoms"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in table.smiles]
    table.to_csv(os.path.join(OUT, "molecules.csv"), index=False)
    print(table.groupby("set").heavy_atoms.agg(["size", "mean"]).round(1))


def matched_gain(v, mask, prior, bins):
    """Size-matched mean difference set - prior in sd of the prior (3 heavy-atom bins); molecules of a set may repeat across proteins, bins are fixed."""
    gains, weights = [], []
    for k in range(3):
        a, b = v[mask & (bins == k)].dropna(), v[prior & (bins == k)].dropna()
        if len(a) >= 15 and len(b) >= 15:
            gains.append(a.mean() - b.mean())
            weights.append(min(len(a), len(b)))
    sd = v[prior].std()
    return np.average(gains, weights=weights) / sd if gains else float("nan")


def consensus_intervals(mols, data, prior, bins, sets, controls, n_boot=300, seed=0):
    """Table of the consensus gain on each protein and in each contrast with 95 % bootstrap intervals (molecules of the set and of the prior resampled)."""
    rng = np.random.default_rng(seed)
    col = SCORERS["consensus"]
    z = {p: (data[p][col] - data[p][col][prior].mean()) / data[p][col][prior].std() for p in data}
    series = {"HER2": z["her2"], **{c.upper(): z[c] for c in controls}, **{f"HER2 - {c.upper()}": z["her2"] - z[c] for c in controls}}
    L = ["## Consensus gain with 95 % bootstrap intervals (size-matched, prior sd)\n", "| set | " + " | ".join(series) + " |", "|---|" + "---|" * len(series)]
    idx_p = np.where(prior)[0]
    for s in sets:
        idx_s = np.where(mols.set == s)[0]
        cells = []
        for v in series.values():
            draws = []
            for _ in range(n_boot):
                i = np.concatenate([rng.choice(idx_s, len(idx_s)), rng.choice(idx_p, len(idx_p))])
                is_set = pd.Series(np.arange(len(i)) < len(idx_s))
                draws.append(matched_gain(pd.Series(v.values[i]), is_set, ~is_set, pd.Series(bins.values[i])))
            lo, hi = np.nanpercentile(draws, [2.5, 97.5])
            cells.append(f"{matched_gain(v, mols.set == s, prior, bins):+.2f} [{lo:+.2f}, {hi:+.2f}]")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    raw = {s: (data["her2"][col] - data[controls[0]][col])[mols.set == s].mean() for s in ["prior", *sets]}
    L += ["", f"Raw consensus HER2 - {controls[0].upper()}, mean per set: " + ", ".join(f"{k} {v:+.3f}" for k, v in raw.items()) + "\n"]
    return L


def report(controls=("parp1", "cdk6")):
    mols = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles").set_index("smiles")
    data = {p: pd.read_csv(os.path.join(OUT, f"{p}.csv")).drop_duplicates("smiles").set_index("smiles").reindex(mols.index) for p in ("her2", *controls)}
    # a molecule listed under two sets (rare) keeps its first set; the prior is the mask of set == prior
    prior = mols.set == "prior"
    edges = np.quantile(mols.heavy_atoms, [1 / 3, 2 / 3])
    bins = pd.Series(np.digitize(mols.heavy_atoms.values, edges), index=mols.index)
    sets = [s for s in mols.set.unique() if s != "prior"]
    L = ["# Run B and the GenScore-only run on HER2 and control proteins (Uni-Dock chain, Uni-Dock poses)\n",
         "Gain = size-matched (3 heavy-atom bins) mean difference of the set over the prior playouts, in sd of the prior, per protein; contrast = z(HER2) - z(control) with z from the prior's mean and sd on each protein. Higher = better everywhere.\n",
         "Heavy atoms (mean): " + ", ".join(f"{s} {mols.heavy_atoms[mols.set == s].mean():.1f}" for s in ["prior", *sets]) + ".\n"]
    for control in controls:
        C = control.upper()
        L += [f"## HER2 against {C}\n",
              f"| scorer | set | gain HER2 | gain {C} | gain contrast | higher on HER2 (share) | Spearman HER2 vs {C} |", "|---|---|---|---|---|---|---|"]
        for name, col in SCORERS.items():
            u = {p: utility(data[p], col) for p in ("her2", control)}
            z = {p: (u[p] - u[p][prior].mean()) / u[p][prior].std() for p in u}
            contrast = z["her2"] - z[control]
            for s in ["prior", *sets]:
                m = mols.set == s
                gh = matched_gain(z["her2"], m, prior, bins) if s != "prior" else float("nan")
                gc = matched_gain(z[control], m, prior, bins) if s != "prior" else float("nan")
                gd = matched_gain(contrast, m, prior, bins) if s != "prior" else float("nan")
                ok = m & u["her2"].notna() & u[control].notna()
                sp = spearmanr(u["her2"][ok], u[control][ok]).statistic
                L.append(f"| {name} | {s} | {gh:+.2f} | {gc:+.2f} | {gd:+.2f} | {(contrast[ok] > 0).mean():.2f} | {sp:.2f} |")
        L.append("")
    L += consensus_intervals(mols, data, prior, bins, sets, controls)
    path = os.path.join(OUT, "run_selectivity.md")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "select":
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 120
        args = [a for a in args if a != str(n)]
        select(*(args[:2] if len(args) >= 2 else RUNS), n=n)
    elif command == "report":
        report(tuple(sys.argv[2:]) or ("parp1", "cdk6"))
    else:
        print(__doc__)
