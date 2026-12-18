"""Two campaign runs compared on the RAW oracle columns of their buffers (2026-12-17), CPU only.

Built for run B (`campaign_sample_gnrpa_vq`, label min(GenScore, CNN, Vina-type)) against the GenScore-only run (`campaign_sample_gnrpa_g`, label GenScore):
the labels live on different scales, so neither the reward nor `gain vs prior` is comparable, but every molecule of both buffers carries the same raw
columns (GenScore, CNN affinity, Uni-Dock energy, SA, QED). For each run: the molecules of the last rounds (all slices, and the unbiased `random` slice)
against the run's own round-0 bootstrap molecules (random playouts of the same prior), size-matched in three heavy-atom bins, in sd of the bootstrap;
chemistry flags (nitrile, ester, rings, heavy atoms); how the other scorers follow the optimised one; progress per round.

    PYTHONPATH=. python evaluation/compare_gnrpa_runs.py [RUN_A RUN_B] [--last 5]     # default: campaign_sample_gnrpa_g campaign_sample_gnrpa_vq; writes result/compare_runs/<A>_vs_<B>.md
"""

import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

sys.path.insert(0, ".")
from learning.buffer import Buffer                     # noqa: E402

RDLogger.DisableLog("rdApp.*")
COLUMNS = {"GenScore": ("genscore_mean", 1), "CNN affinity": ("unidock_cnn_affinity", 1), "Vina-type energy (flipped)": ("unidock_affinity", -1)}
NITRILE, ESTER = Chem.MolFromSmarts("C#N"), Chem.MolFromSmarts("[#6]C(=O)O[#6]")


def load(run):
    rows = Buffer(os.path.join("data/buffers/her2", run)).rows()
    data = []
    for r in rows:
        v = r["values"]
        if "genscore_mean" not in v or "unidock_cnn_affinity" not in v or "unidock_affinity" not in v:
            continue
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is None:
            continue
        data.append({"smiles": r["smiles"], "round": r["round"], "slice": (r.get("meta") or {}).get("slice", ""), "heavy": mol.GetNumHeavyAtoms(),
                     "rings": mol.GetRingInfo().NumRings(), "nitrile": int(mol.HasSubstructMatch(NITRILE)), "ester": int(mol.HasSubstructMatch(ESTER)),
                     "sa": v.get("sa_score"), "qed": v.get("qed"), **{name: sign * v[col] for name, (col, sign) in COLUMNS.items()}})
    return pd.DataFrame(data)


def matched_gain(frame, base, column, edges):
    """Size-matched mean difference frame - base in sd of base (3 heavy-atom bins)."""
    a, b = frame.assign(bin=np.digitize(frame.heavy, edges)), base.assign(bin=np.digitize(base.heavy, edges))
    gains, weights = [], []
    for k in range(3):
        x, y = a[a.bin == k][column], b[b.bin == k][column]
        if len(x) >= 20 and len(y) >= 20:
            gains.append(x.mean() - y.mean())
            weights.append(min(len(x), len(y)))
    return np.average(gains, weights=weights) / base[column].std() if gains else float("nan")


def main(run_a, run_b, last):
    runs = {n: load(n) for n in (run_a, run_b)}
    L = [f"# {run_a} against {run_b}: raw oracle columns of the two buffers\n",
         f"Last {last} search rounds against the run's own round-0 bootstrap (random playouts). Gain = size-matched (3 heavy-atom bins) mean difference in sd of the bootstrap; higher = better for every column "
         "(the Uni-Dock energy is flipped). `random` = the unbiased slice of each round (150 molecules), `all` = every labelled molecule of those rounds (top, uncertain, random slices).\n"]
    top_round = max(runs[run_a]["round"].max(), runs[run_b]["round"].max())
    first = top_round - last + 1
    base = {n: d[d["round"] == 0] for n, d in runs.items()}
    edges = np.quantile(pd.concat(base.values()).heavy, [1 / 3, 2 / 3])
    L += ["## 1. Gain over the bootstrap on each raw column\n", "| run | molecules | slice | " + " | ".join(COLUMNS) + " | SA (lower = better) | QED | heavy atoms |", "|---|---|---|" + "---|" * (len(COLUMNS) + 3)]
    for n, d in runs.items():
        late = d[d["round"] >= first]
        for name, sel in (("random", late[late.slice == "random"]), ("all", late), ("top", late[late.slice == "top"])):
            cells = [f"{matched_gain(sel, base[n], c, edges):+.2f}" for c in COLUMNS]
            L.append(f"| {n} | {len(sel)} | {name} | " + " | ".join(cells) + f" | {sel.sa.mean():.2f} (bootstrap {base[n].sa.mean():.2f}) | {sel.qed.mean():.2f} ({base[n].qed.mean():.2f}) | {sel.heavy.mean():.1f} ({base[n].heavy.mean():.1f}) |")
    L += ["\n## 2. Chemistry of the last rounds (each cell: `random` slice / `top` slice)\n", "| run | nitrile share | ester share | rings (mean) | heavy atoms (mean) | SA (mean) |", "|---|---|---|---|---|---|"]
    for n, d in runs.items():
        late = d[d["round"] >= first]
        r, t = late[late.slice == "random"], late[late.slice == "top"]
        L.append(f"| {n} | " + " | ".join(f"{r[c].mean():{f}} / {t[c].mean():{f}}" for c, f in (("nitrile", ".3f"), ("ester", ".3f"), ("rings", ".2f"), ("heavy", ".1f"), ("sa", ".2f"))) + " |")
    L += [""]
    L += [
          "## 3. Do the scorers that were not optimised follow? (last rounds, `random` slice, Spearman)\n", "| run | GenScore vs CNN | GenScore vs Vina-type | CNN vs Vina-type | GenScore vs heavy atoms | CNN vs heavy atoms |", "|---|---|---|---|---|---|"]
    for n, d in runs.items():
        r = d[(d["round"] >= first) & (d.slice == "random")]
        s = lambda a, b: f"{spearmanr(r[a], r[b])[0]:.2f}"
        L.append(f"| {n} | {s('GenScore', 'CNN affinity')} | {s('GenScore', 'Vina-type energy (flipped)')} | {s('CNN affinity', 'Vina-type energy (flipped)')} | {s('GenScore', 'heavy')} | {s('CNN affinity', 'heavy')} |")
    L += ["\n## 4. The best molecules by GenScore of the last rounds (top 100 of all labelled): do the other columns agree?\n", "| run | GenScore | CNN affinity | Vina-type energy | SA | heavy atoms | nitrile share | ester share |", "|---|---|---|---|---|---|---|---|"]
    for n, d in runs.items():
        late = d[d["round"] >= first].drop_duplicates("smiles").sort_values("GenScore", ascending=False).head(100)
        L.append(f"| {n} | {late.GenScore.mean():.1f} | {late['CNN affinity'].mean():.2f} | {-late['Vina-type energy (flipped)'].mean():.2f} | {late.sa.mean():.2f} | {late.heavy.mean():.1f} | {late.nitrile.mean():.2f} | {late.ester.mean():.2f} |")
    L += ["\n## 5. Progress per round: mean of the `random` slice (GenScore | CNN affinity | heavy atoms)\n", "| round | " + " | ".join(f"{n}" for n in runs) + " |", "|---|" + "---|" * len(runs)]
    for r in range(1, top_round + 1):
        cells = []
        for n, d in runs.items():
            x = d[(d["round"] == r) & (d.slice == "random")]
            cells.append(f"{x.GenScore.mean():.1f} | {x['CNN affinity'].mean():.2f} | {x.heavy.mean():.1f}" if len(x) else "n/a")
        L.append(f"| {r} | " + " | ".join(cells) + " |")
    overlap = len(set(runs[run_a].smiles) & set(runs[run_b].smiles))
    L.append(f"\nMolecules in both buffers: {overlap} (of {runs[run_a].smiles.nunique()} and {runs[run_b].smiles.nunique()}).\n")
    os.makedirs("result/compare_runs", exist_ok=True)
    path = f"result/compare_runs/{run_a}_vs_{run_b}.md"
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 5
    if "--last" in sys.argv:
        args = [a for a in args if a != str(last)]
    main(*(args if len(args) == 2 else ["campaign_sample_gnrpa_g", "campaign_sample_gnrpa_vq"]), last)
