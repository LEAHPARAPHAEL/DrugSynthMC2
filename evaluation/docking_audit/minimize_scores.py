"""Vina vs Vinardo, scored as they are or after a local minimisation of the Uni-Dock pose, in the protein swap (2026-12-17).

Question: can Vinardo replace the Vina-type energy in the campaign's consensus (min of GenScore, CNN and a Vina-type term), and does relaxing
the Uni-Dock pose under the scoring function (`gnina --minimize`: gradient descent from the given pose, no search) change binder / decoy
AUROC or protein specificity? Same molecules and proteins as `classical_scores.py` (80 benchmark + 40 prior + 40 loop molecules on HER2,
CDK6, EGFR; first Uni-Dock pose). Per ligand four GNINA calls (no CNN): `vina` and `vinardo`, each with `--score_only` and `--minimize`,
plus one `--minimize --scoring vinardo --cnn_scoring rescore` call for the CNN affinity of the relaxed pose. GenScore and the CNN of the
unrelaxed pose come from the labels of `protein_swap.py` (`result/docking_swap/<protein>.csv`, same Uni-Dock poses). Output
`result/docking_swap/minimize/<protein>.csv`; `report` writes `minimize_report.md`.

    PYTHONPATH=. PATH=<obabel on PATH> python evaluation/docking_audit/minimize_scores.py run her2 cdk6 egfr
    PYTHONPATH=. python evaluation/docking_audit/minimize_scores.py report
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classical_scores as C                               # noqa: E402  (poses, GNINA path)
import pose_swap as P                                      # noqa: E402

OUT = P.OUT
VARIANTS = {"vina_so": ("vina", "--score_only"), "vina_min": ("vina", "--minimize"),
            "vinardo_so": ("vinardo", "--score_only"), "vinardo_min": ("vinardo", "--minimize")}
PROTEINS = ["her2", "cdk6", "egfr", "esr1", "parp1"]            # kinases first, then the non-kinase controls


def gnina_call(receptor, poses, scoring, mode, cnn):
    """{index: (minimizedAffinity, CNNaffinity or None)} of one gnina call on the given poses."""
    from rdkit import Chem, RDLogger

    with tempfile.TemporaryDirectory() as directory:
        sdf, out = os.path.join(directory, "in.sdf"), os.path.join(directory, "out.sdf")
        writer = Chem.SDWriter(sdf)
        for i, mol in poses.items():
            mol = Chem.Mol(mol)
            mol.SetProp("_Name", f"l{i}")
            writer.write(mol)
        writer.close()
        cmd = [C.GNINA, "--receptor", receptor, "--ligand", sdf, "-o", out, mode, "--scoring", scoring, "--cnn_scoring", cnn, "--cpu", "4"]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if done.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"gnina {scoring} {mode} failed: {(done.stderr or done.stdout)[-300:]}")
        RDLogger.DisableLog("rdApp.*")
        result = {}
        for mol in Chem.SDMolSupplier(out, removeHs=False, sanitize=False):
            if mol is not None and mol.HasProp("minimizedAffinity"):
                cnn_aff = float(mol.GetProp("CNNaffinity")) if mol.HasProp("CNNaffinity") else None
                result[int(mol.GetProp("_Name")[1:])] = (float(mol.GetProp("minimizedAffinity")), cnn_aff)
        return result


def run(proteins):
    folder = os.path.join(OUT, "minimize")
    os.makedirs(folder, exist_ok=True)
    for protein in proteins:
        path = os.path.join(folder, f"{protein}.csv")
        if os.path.exists(path):
            print("skip", protein, "(done)")
            continue
        smiles = P.molecule_list(False)
        poses, affinity, receptor = C.dock_first_poses(protein, smiles)
        frame = pd.DataFrame({"smiles": smiles})
        frame["unidock"] = [affinity.get(i) for i in range(len(smiles))]
        for name, (scoring, mode) in VARIANTS.items():
            scores = gnina_call(receptor, poses, scoring, mode, "none")
            frame[name] = [scores.get(i, (None, None))[0] for i in range(len(smiles))]
        both = gnina_call(receptor, poses, "vinardo", "--minimize", "rescore")
        frame["cnn_after_vinardo_min"] = [both.get(i, (None, None))[1] for i in range(len(smiles))]
        frame.to_csv(path, index=False)
        print(f"{protein}: {int(frame.drop(columns='smiles').notna().all(axis=1).sum())}/{len(smiles)} scored by every variant", flush=True)


# ---------------------------------------------------------------- report

def report():
    from scipy.stats import spearmanr

    mols = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles").set_index("smiles")
    new = {p: pd.read_csv(os.path.join(OUT, "minimize", f"{p}.csv")).set_index("smiles") for p in PROTEINS if os.path.exists(os.path.join(OUT, "minimize", f"{p}.csv"))}
    old = {p: pd.read_csv(os.path.join(OUT, f"{p}.csv")).drop_duplicates("smiles").set_index("smiles") for p in new}
    bench = mols[mols.set.isin(["active", "decoy"])]
    gen = mols[mols.set.isin(["prior", "optimised"])]
    y = (bench.set == "active").astype(int).values
    # component scores, higher = better; Vina-type terms are normalised with the HER2 prior playouts' 5th / 95th percentile (as for a campaign)
    prior = mols[mols.set == "prior"].index
    comps = {p: pd.DataFrame(index=new[p].index) for p in new}
    for p in new:
        comps[p]["G"] = ((old[p].genscore_mean - 10) / 70).clip(0, 1).reindex(new[p].index)
        comps[p]["C"] = ((old[p].unidock_cnn_affinity - 5) / 4).clip(0, 1).reindex(new[p].index)
        comps[p]["Cmin"] = ((new[p].cnn_after_vinardo_min - 5) / 4).clip(0, 1)
    cols = ["unidock"] + list(VARIANTS)
    for c in cols:
        lo, hi = np.percentile(-new["her2"][c].reindex(prior).dropna(), [5, 95])
        for p in new:
            comps[p]["V_" + c] = ((-new[p][c] - lo) / (hi - lo)).clip(0, 1)
    formulas = {"G,C (current)": ["G", "C"], "G,C,Vina-type (Uni-Dock energy; run B)": ["G", "C", "V_unidock"],
                "G,C,Vinardo": ["G", "C", "V_vinardo_so"], "G,C,Vinardo after minimize": ["G", "C", "V_vinardo_min"],
                "G,C,Vina after minimize": ["G", "C", "V_vina_min"], "G,Cmin,Vinardo after minimize": ["G", "Cmin", "V_vinardo_min"]}
    scores = {p: {"raw " + c: -new[p][c] for c in cols} for p in new}
    for p in new:
        for name, parts in formulas.items():
            scores[p][name] = comps[p][parts].min(axis=1)
    names = ["raw " + c for c in cols] + list(formulas)
    size = bench.heavy_atoms.values.astype(float)

    lines = ["# Vina and Vinardo, as scored and after minimisation of the Uni-Dock pose\n",
             "`so` = `--score_only` (pose as docked), `min` = `--minimize` (local relaxation under that function), `unidock` = the Uni-Dock energy. "
             "Formulas: min of the normalised components (G = GenScore 10..80, C = CNN affinity 5..9, Vina-type terms normalised with the 5th / 95th percentile of the HER2 prior playouts, the same range on every protein). Higher = better.\n",
             "## 1. Binders vs decoys (80 molecules; 95 % interval about +-0.12): AUROC [size-removed]\n",
             "| scorer | " + " | ".join(new) + " | " + " | ".join(f"HER2 - {q.upper()}" for q in new if q != "her2") + " |", "|---|" + "---|" * (2 * len(new) - 1)]
    for n in names:
        aur, cells = {}, []
        for p in new:
            u = scores[p][n].reindex(bench.index).astype(float)
            ok = u.notna().values
            res = u.values[ok] - np.polyval(np.polyfit(size[ok], u.values[ok], 1), size[ok])
            aur[p] = P.auroc(y[ok], u.values[ok])
            cells.append(f"{aur[p]:.2f} [{P.auroc(y[ok], res):.2f}]")
        gaps = [f"{aur['her2'] - aur[q]:+.2f}" for q in new if q != "her2"]
        lines.append(f"| {n} | " + " | ".join(cells) + " | " + " | ".join(gaps) + " |")
    others = [q for q in new if q != "her2"]
    lines += ["\n## 2. How ligand-driven? Spearman of the same molecules' scores between HER2 and another protein\n",
              "| set | scorer | " + " | ".join(f"HER2 vs {q.upper()}" for q in others) + " | heavy atoms (HER2) |", "|---|---|" + "---|" * (len(others) + 1)]
    for gname, group in (("benchmark", bench), ("prior + loop", gen)):
        for n in names:
            cells = []
            for q in others:
                a, b = scores["her2"][n].reindex(group.index).astype(float), scores[q][n].reindex(group.index).astype(float)
                ok = a.notna() & b.notna()
                cells.append(f"{spearmanr(a[ok], b[ok]).statistic:.2f}" if ok.sum() >= 20 else "n/a")
            ok = scores["her2"][n].reindex(group.index).notna()
            lines.append(f"| {gname} | {n} | " + " | ".join(cells) + f" | {spearmanr(scores['her2'][n].reindex(group.index)[ok], group.heavy_atoms[ok]).statistic:.2f} |")
    # 3. loop gain: 40 prior vs 40 optimised molecules, size matched in three heavy-atom bins
    pri, opt = list(P.molecule_list(False)[len(bench):])[:P.SUBSET], list(P.molecule_list(False)[len(bench) + P.SUBSET:])
    both = pri + opt
    edges = np.quantile(mols.heavy_atoms.reindex(both), [1 / 3, 2 / 3])
    bins = np.digitize(mols.heavy_atoms.reindex(both).values, edges)
    lines += ["\n## 3. What did the loop learn? Size-matched gain of the 40 loop molecules over the 40 prior playouts, in prior sd (the loop saw HER2 only)\n",
              "| scorer | " + " | ".join(new) + " |", "|---|" + "---|" * len(new)]
    for n in names:
        cells = []
        for p in new:
            frame = pd.DataFrame({"v": scores[p][n].reindex(both).values, "set": ["prior"] * len(pri) + ["opt"] * len(opt), "bin": bins}).dropna()
            gains, weights = [], []
            for _, g in frame.groupby("bin"):
                a, b = g[g.set == "opt"].v, g[g.set == "prior"].v
                if len(a) >= 4 and len(b) >= 4:
                    gains.append(a.mean() - b.mean())
                    weights.append(min(len(a), len(b)))
            sd = frame[frame.set == "prior"].v.std()
            cells.append(f"{np.average(gains, weights=weights) / sd:+.2f}" if gains and sd > 0 else "n/a")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    ok = new["her2"][["vinardo_so", "vinardo_min", "vina_so", "vina_min"]].dropna()
    lines += ["\n## 4. What does the minimisation do?\n", "| function | mean as docked | mean minimised | molecules worse than -3 as docked (kcal/mol) | after minimising |", "|---|---|---|---|---|"]
    for f in ("vina", "vinardo"):
        a, b = ok[f + "_so"], ok[f + "_min"]
        lines.append(f"| {f} (HER2, {len(ok)} molecules) | {a.mean():.2f} | {b.mean():.2f} | {(a > -3).sum()} | {(b > -3).sum()} |")
    with open(os.path.join(OUT, "minimize_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        run(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        print(__doc__)
