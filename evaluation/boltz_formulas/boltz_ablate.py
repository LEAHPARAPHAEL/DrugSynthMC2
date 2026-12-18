"""Boltz-2 ablations on a few molecules: how fast can it go (reduced settings) and how much of its binder probability depends on the target?

    PYTHONPATH=. python evaluation/boltz_formulas/boltz_ablate.py select [N]          # N molecules spread over the labelled probability range
    PYTHONPATH=. python evaluation/boltz_formulas/boltz_ablate.py run CONDITION...     # run named conditions (appended to results.csv, resumable)
    PYTHONPATH=. python evaluation/boltz_formulas/boltz_ablate.py report [SETTING]     # tables
    ABLATE_OUT=result/boltz_ablate_bench PYTHONPATH=. python evaluation/boltz_formulas/boltz_ablate.py select_bench   # the 80 HER2 binder / decoy benchmark molecules
    ABLATE_OUT=result/boltz_ablate_bench PYTHONPATH=. python evaluation/boltz_formulas/boltz_ablate.py report_bench   # AUROC binders vs decoys per condition, potency
    ABLATE_OUT=result/boltz_ablate_gen PYTHONPATH=. python evaluation/boltz_formulas/boltz_ablate.py select_gen     # 40 prior + 40 loop molecules of the docking swap
    PYTHONPATH=. python evaluation/boltz_formulas/boltz_ablate.py report_gen          # HER2 vs PARP1: benchmark + generated molecules (EXPERIMENTS.md 3.28)

Conditions (`CONDITIONS` below) = (protein, alignment, Boltz settings). The molecules were labelled before with the HER2 alignment and Boltz's default settings
(`result/boltz_formulas` + run B + coverage batches), which is condition `default`. Settings experiments keep the protein and the alignment; the protein
experiments use an empty alignment for every protein (the real HER2 alignment is the only one we have), so `her2_noMSA` is the reference for them.
One `boltz predict` call per condition over all molecules; the seconds per molecule include the checkpoint loading (about 45 s) divided by N.
Output folder `result/boltz_ablate/`: molecules.csv, results.csv, report.md, work/ (inputs and predictions).
"""
import csv
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

OUT = os.environ.get("ABLATE_OUT", "result/boltz_ablate")     # ABLATE_OUT=result/boltz_ablate_bench for the benchmark run
BINARY = os.path.expanduser("~/.cache/dsmc-benchmark/env-boltz/bin/boltz")
CACHE = os.path.expanduser("~/.boltz")
HER2_MSA = os.path.abspath("data/proteins/her2/boltz2.a3m")
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
         "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

# Boltz settings; None = Boltz's own default (recycling 3, sampling 200 steps, affinity: 200 steps x 5 diffusion samples)
SETTINGS = {
    "default": {},
    "aff1": {"--diffusion_samples_affinity": 1},
    "aff1_rec1": {"--diffusion_samples_affinity": 1, "--recycling_steps": 1},
    "aff1_rec1_s50": {"--diffusion_samples_affinity": 1, "--recycling_steps": 1, "--sampling_steps": 50, "--sampling_steps_affinity": 50},
    "aff1_rec1_s20": {"--diffusion_samples_affinity": 1, "--recycling_steps": 1, "--sampling_steps": 20, "--sampling_steps_affinity": 20},
}


def sequence_from_seqres(path, chain="A"):
    seq = []
    for line in open(path):
        if line.startswith("SEQRES") and line[11] == chain:
            seq += [THREE.get(r, "X") for r in line[19:].split()]
    return "".join(seq)


def her2_sequence():
    """The query of the alignment (HER2 kinase domain, residues 706-993)."""
    lines, started = [], False
    for line in open(HER2_MSA):
        if line.startswith(">"):
            if started:
                break
            started = True
        elif started:
            lines.append(line.strip())
    return "".join(lines)


def pocket_residues(min_share=0.25, cutoff=4.5):
    """Residue numbers (1-based index in the HER2 sequence) in contact (any heavy atom within `cutoff` A) with the ligand in at least `min_share` (default 25 %) of
    the saved Boltz-2 poses of the run-B batch."""
    from evaluation.boltz_formulas.hinge_check import read_cif
    cifs = glob.glob("result/boltz_run_B/boltz/*/boltz/boltz_results_inputs/predictions/m*/m*_model_0.cif")
    counts, n = {}, 0
    for cif in cifs:
        prot, lig = read_cif(cif)
        heavy = [a[5] for a in lig if a[2] != "H"]
        if not heavy:
            continue
        n += 1
        touched = set()
        for p in prot:
            if p[2] == "H" or not p[4].isdigit():
                continue
            if any(math.dist(p[5], q) < cutoff for q in heavy):
                touched.add(int(p[4]))
        for r in touched:
            counts[r] = counts.get(r, 0) + 1
    return sorted(r for r, c in counts.items() if c / n >= min_share), n


def conditions():
    her2 = her2_sequence()
    pocket, n = pocket_residues()
    scrambled = "".join("A" if (i + 1) in pocket and c not in "GA" else c for i, c in enumerate(her2))
    return {
        "her2_noMSA": {"sequence": her2, "msa": "empty"},
        "her2_pocketAla": {"sequence": scrambled, "msa": "empty", "note": f"{len(pocket)} pocket residues (contact in >= 25 % of {n} poses) -> Ala"},
        "esr1_lbd_noMSA": {"sequence": sequence_from_seqres("data/targets/ESR1/1GWR.pdb"), "msa": "empty"},
        "cdk6_noMSA": {"sequence": sequence_from_seqres("data/targets/CDK6/5L2I.pdb"), "msa": "empty"},
        "parp1_noMSA": {"sequence": sequence_from_seqres("data/targets/PARP1/7KK4.pdb"), "msa": "empty"},    # non-kinase control (PARP1 catalytic domain, 352 residues)
    }


def select(n):
    from evaluation.boltz_formulas.labels import load
    d = load()
    g = d[d.group.str.startswith("gen:") & (d.heavy_atoms <= 32)].sort_values("y").reset_index(drop=True)
    idx = np.unique(np.round(np.linspace(0, len(g) - 1, n)).astype(int))
    out = g.iloc[idx][["smiles", "y", "group", "heavy_atoms", "sa", "qed", "genscore_mean", "unidock_affinity"]].rename(columns={"y": "prob_default"})
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "molecules.csv"), index=False)
    print(out.describe().round(2).to_string())


def run(names):
    mols = pd.read_csv(os.path.join(OUT, "molecules.csv"))
    protein = conditions()
    results = os.path.join(OUT, "results.csv")
    done = set()
    if os.path.exists(results):                                # a condition with no label at all (crashed run) is not done: drop its rows so it is rerun
        old = pd.read_csv(results)
        labelled = old.groupby("condition").prob.count()
        old = old[old.condition.isin(labelled[labelled > 0].index)]
        old.to_csv(results, index=False)
        done = set(old.condition)
    for name in names:
        if name in done:
            print("skip", name, "(done)")
            continue
        if "@" in name:                                   # <settings>@<protein condition>
            setting, prot = name.split("@")
        elif name in SETTINGS:
            setting, prot = name, "her2_real"
        else:
            setting, prot = "default", name
        flags = SETTINGS[setting]
        folder = os.path.abspath(os.path.join(OUT, "work", name.replace("@", "_")))
        os.makedirs(os.path.join(folder, "inputs"), exist_ok=True)
        if prot == "her2_real":
            sequence, msa = her2_sequence(), HER2_MSA
        else:
            sequence, msa = protein[prot]["sequence"], protein[prot]["msa"]
        for i, smi in enumerate(mols.smiles):
            open(os.path.join(folder, "inputs", f"m{i}.yaml"), "w").write(
                f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {sequence}\n      msa: {msa}\n"
                f"  - ligand:\n      id: B\n      smiles: '{smi}'\nproperties:\n  - affinity:\n      binder: B\n")
        command = [BINARY, "predict", os.path.join(folder, "inputs"), "--out_dir", os.path.join(folder, "boltz"), "--cache", CACHE, "--no_kernels", "--seed", "0",
                   "--diffusion_samples", "1", "--recycling_steps", "3"]
        for flag, value in flags.items():
            if flag in command:
                command[command.index(flag) + 1] = str(value)
            else:
                command += [flag, str(value)]
        start = time.time()
        for attempt in range(3):                              # Boltz skips finished predictions, so a rerun only does what crashed (GPU memory on big ligands)
            with open(os.path.join(folder, "boltz.log"), "a") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            done_n = len(glob.glob(os.path.join(folder, "boltz", "boltz_results_inputs", "predictions", "m*", "affinity_m*.json")))
            if done_n >= len(mols):
                break
        wall = time.time() - start
        rows = []
        for i, smi in enumerate(mols.smiles):
            base_dir = os.path.join(folder, "boltz", "boltz_results_inputs", "predictions", f"m{i}")
            try:
                a = json.load(open(os.path.join(base_dir, f"affinity_m{i}.json")))
                c = json.load(open(os.path.join(base_dir, f"confidence_m{i}_model_0.json")))
                rows.append({"condition": name, "smiles": smi, "prob": a["affinity_probability_binary"], "pic50": 6 - a["affinity_pred_value"],
                             "ligand_iptm": c.get("ligand_iptm"), "complex_plddt": c.get("complex_plddt"), "seconds_per_molecule": wall / len(mols)})
            except (OSError, KeyError, ValueError):
                rows.append({"condition": name, "smiles": smi, "prob": None, "pic50": None, "ligand_iptm": None, "complex_plddt": None, "seconds_per_molecule": wall / len(mols)})
        new = not os.path.exists(results)
        with open(results, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"{name}: {sum(r['prob'] is not None for r in rows)}/{len(rows)} labelled, {wall:.0f} s, {wall / len(mols):.1f} s per molecule", flush=True)


def report(setting="default"):
    """`setting`: the Boltz settings the protein conditions were run at (their names are `<setting>@<protein>`)."""
    from scipy.stats import spearmanr
    mols = pd.read_csv(os.path.join(OUT, "molecules.csv"))
    r = pd.read_csv(os.path.join(OUT, "results.csv"))
    wide = r.pivot(index="smiles", columns="condition", values="prob")
    wide["default"] = mols.set_index("smiles").prob_default
    secs = r.groupby("condition").seconds_per_molecule.first()
    lines = ["# Boltz-2 ablations\n", f"{len(mols)} molecules (generated, <= 32 heavy atoms, spread over the labelled probability range).\n"]

    def block(title, ref, names):
        lines.append(f"\n## {title} (reference: `{ref}`)\n")
        lines.append("| condition | n | Spearman with ref | Pearson | mean abs diff | mean prob | s / molecule |")
        lines.append("|---|---|---|---|---|---|---|")
        for n in names:
            if n not in wide or n == ref:
                continue
            ok = wide[[ref, n]].dropna()
            if len(ok) < 5:
                continue
            lines.append(f"| {n} | {len(ok)} | {spearmanr(ok[ref], ok[n])[0]:.2f} | {np.corrcoef(ok[ref], ok[n])[0, 1]:.2f} | {(ok[ref] - ok[n]).abs().mean():.3f} | "
                         f"{ok[n].mean():.3f} | {secs.get(n, float('nan')):.0f} |")
    settings = [c for c in wide.columns if "@" not in c and c in SETTINGS]
    block("Reduced settings", "default", settings)
    prot = [c for c in wide.columns if c.endswith("noMSA") or c.endswith("pocketAla") or "@" in c]
    base = setting                                         # real HER2 + alignment at the same settings
    if base in wide:
        block(f"Protein ablation, against the real HER2 run (alignment, `{base}` settings)", base, [base] + prot)
    for noaln in (f"{setting}@her2_noMSA", "her2_noMSA"):
        if noaln in wide:
            block("Protein ablation, against the HER2 run without alignment", noaln, prot)
            break
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def select_bench():
    """The 80-molecule HER2 benchmark (40 ChEMBL binders, 40 matched kinase decoys) with its earlier default-settings Boltz-2 labels."""
    d = "result/docking_audit/her2_enrichment"
    m = pd.read_csv(f"{d}/molecules_80.csv")
    b = pd.read_csv(f"{d}/boltz2_80/pred_boltz2.csv").rename(columns={"probability": "prob_default", "pic50": "pic50_default"})
    out = m.merge(b[["smiles", "prob_default", "pic50_default"]], on="smiles")
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "molecules.csv"), index=False)
    print(len(out), "molecules;", out.source.value_counts().to_dict())


def select_gen(n=40):
    """The generated molecules of the docking swap (`result/docking_swap/molecules.csv`, 3.24): the first n prior playouts and the first n molecules of the loop's last rounds."""
    t = pd.read_csv("result/docking_swap/molecules.csv").drop_duplicates("smiles")
    out = pd.concat([t[t.set == "prior"].head(n), t[t.set == "optimised"].head(n)])[["smiles", "set", "heavy_atoms"]].rename(columns={"set": "source"})
    out["pchembl"] = np.nan
    out["prob_default"] = np.nan
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "molecules.csv"), index=False)
    print(len(out), "molecules;", out.source.value_counts().to_dict())


def select_bz(run="campaign_sample_gnrpa_bz", n_poly=25, n_top=35, n_prior=30, seed=0):
    """Molecules of the Boltz-labelled campaign (`EXPERIMENTS.md` 3.29) for the PARP1 check, with their HER2 probability from the run's own buffer (the same Boltz-2
    setting: reduced, no alignment, seed 0): `polynitro` = 3 or more nitro groups (rounds 4-8), `top` = the `top` slice of rounds 4-8 without them, `prior` = round 0.
    Use with ABLATE_OUT=result/boltz_ablate_bz, then `run aff1_rec1_s50@parp1_noMSA`, then `report_bz`."""
    from learning.buffer import Buffer
    from rdkit import Chem
    rng = np.random.default_rng(seed)
    no2 = Chem.MolFromSmarts("[N+](=O)[O-]")
    rows = [r for r in Buffer(os.path.join("data/buffers/her2", run)).rows() if r["values"].get("boltz2_prob") is not None]
    parts = {"polynitro": [], "top": [], "prior": []}
    for r in rows:
        mol = Chem.MolFromSmiles(r["smiles"])
        k = len(mol.GetSubstructMatches(no2))
        slice_ = (r.get("meta") or {}).get("slice", "")
        item = {"smiles": r["smiles"], "heavy_atoms": mol.GetNumHeavyAtoms(), "n_nitro": k, "her2_prob": r["values"]["boltz2_prob"], "round": r["round"]}
        if r["round"] == 0:
            parts["prior"].append(item)
        elif r["round"] >= 4 and k >= 3:
            parts["polynitro"].append(item)
        elif r["round"] >= 4 and slice_ == "top":
            parts["top"].append(item)
    out = []
    for name, n in (("polynitro", n_poly), ("top", n_top), ("prior", n_prior)):
        pick = [parts[name][i] for i in rng.permutation(len(parts[name]))[:n]]
        out += [{**x, "source": name} for x in pick]
    out = pd.DataFrame(out).drop_duplicates("smiles")
    out["pchembl"] = np.nan
    out["prob_default"] = np.nan
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "molecules.csv"), index=False)
    print(len(out), "molecules;", out.source.value_counts().to_dict())


def select_nb(n=100, per_run=8):
    """The `needs_boltz` molecules of the registry (`result/promising_molecules/promising.csv`, `evaluation/promising_molecules.py`): strong on the docking chain, no Boltz-2
    label yet. At most `per_run` per run (best consensus first), the best `n` overall. Label them with `run aff1_rec1_s50@her2_noMSA` (ABLATE_OUT=result/boltz_ablate_nb),
    the same setting as the Boltz-labelled run; `evaluation/promising_molecules.py` reads the result."""
    d = pd.read_csv("result/promising_molecules/promising.csv")
    d = d[d.needs_boltz].sort_values("binding_consensus", ascending=False)
    d = d.groupby("first_run").head(per_run).head(n)
    out = pd.DataFrame({"smiles": d.smiles, "source": d.first_run, "heavy_atoms": d.heavy_atoms, "pchembl": np.nan, "prob_default": np.nan, "binding_consensus": d.binding_consensus})
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "molecules.csv"), index=False)
    print(len(out), "molecules;", out.source.value_counts().to_dict())


def report_bz(control="aff1_rec1_s50@parp1_noMSA"):
    """Boltz-2 HER2 (the run's own labels) against PARP1 for the molecules of `select_bz`: per set the mean probability on each protein, the share higher on HER2,
    the Spearman between them, and the probability by number of nitro groups on both proteins. Writes `<ABLATE_OUT>/report_bz.md`."""
    from scipy.stats import spearmanr
    mols = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles").set_index("smiles")
    r = pd.read_csv(os.path.join(OUT, "results.csv"))
    mols["parp1_prob"] = r[r.condition == control].drop_duplicates("smiles").set_index("smiles").prob
    mols = mols.dropna(subset=["parp1_prob"])
    L = ["# Boltz-2: the Boltz-labelled run's molecules on HER2 and on PARP1\n", "HER2 = the run's own label (reduced setting, no alignment); PARP1 = this check, same setting. contrast = P(HER2) - P(PARP1).\n",
         "| set | n | P(HER2) | P(PARP1) | contrast | share higher on HER2 | Spearman HER2 vs PARP1 | heavy atoms |", "|---|---|---|---|---|---|---|---|"]
    for name in ("prior", "top", "polynitro"):
        m = mols[mols.source == name]
        if len(m) < 3:
            continue
        c = m.her2_prob - m.parp1_prob
        L.append(f"| {name} | {len(m)} | {m.her2_prob.mean():.3f} | {m.parp1_prob.mean():.3f} | {c.mean():+.3f} | {(c > 0).mean():.2f} | {spearmanr(m.her2_prob, m.parp1_prob)[0]:.2f} | {m.heavy_atoms.mean():.1f} |")
    L += ["", "By number of nitro groups (all molecules of the check):", "", "| nitro groups | n | P(HER2) | P(PARP1) |", "|---|---|---|---|"]
    for label, mask in (("0", mols.n_nitro == 0), ("1-2", mols.n_nitro.between(1, 2)), ("3-4", mols.n_nitro.between(3, 4)), ("5 or more", mols.n_nitro >= 5)):
        m = mols[mask]
        if len(m):
            L.append(f"| {label} | {len(m)} | {m.her2_prob.mean():.3f} | {m.parp1_prob.mean():.3f} |")
    L += ["", f"Spearman of P(PARP1) with the number of nitro groups {spearmanr(mols.n_nitro, mols.parp1_prob)[0]:.2f}, of P(HER2) {spearmanr(mols.n_nitro, mols.her2_prob)[0]:.2f}; with heavy atoms PARP1 {spearmanr(mols.heavy_atoms, mols.parp1_prob)[0]:.2f}, HER2 {spearmanr(mols.heavy_atoms, mols.her2_prob)[0]:.2f}.\n"]
    with open(os.path.join(OUT, "report_bz.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def report_gen(her2="aff1_rec1_s50@her2_noMSA", control="aff1_rec1_s50@parp1_noMSA", gen_dir="result/boltz_ablate_gen", bench_dir="result/boltz_ablate_bench"):
    """HER2 against a control protein in Boltz-2 (same reduced settings, no alignment), on the benchmark (binders / decoys) and on generated molecules (prior vs loop):
    the Boltz-2 counterpart of `evaluation/docking_audit/generated_selectivity.py` (`EXPERIMENTS.md` 3.27 point 4). Writes `<gen_dir>/report_gen.md`."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    frames = []
    for folder in (bench_dir, gen_dir):
        m = pd.read_csv(os.path.join(folder, "molecules.csv"))
        r = pd.read_csv(os.path.join(folder, "results.csv"))
        w = r.pivot(index="smiles", columns="condition", values="prob")
        m = m.set_index("smiles")
        m["her2"], m["control"] = w.get(her2), w.get(control)
        frames.append(m[["source", "heavy_atoms", "her2", "control"]].reset_index())
    d = pd.concat(frames).drop_duplicates("smiles").dropna(subset=["her2", "control"])
    d["contrast"] = d.her2 - d.control
    d["set"] = d.source.map({"active": "binders", "optimised": "loop", "prior": "prior"}).fillna("decoys")
    L = ["# Boltz-2: HER2 against " + control.split("@")[-1].replace("_noMSA", "").upper() + " (reduced settings, no alignment, seed 0)\n",
         "Binder probability (0..1). contrast = P(HER2) - P(control). binders / decoys = the 80-molecule benchmark, prior / loop = 40 prior playouts and 40 molecules of the loop's last rounds (the docking swap's subset).\n",
         "## 1. Mean probability per set\n", "| set | n | HER2 | control | contrast | share higher on HER2 | Spearman HER2 vs control |", "|---|---|---|---|---|---|---|"]
    for s in ("binders", "decoys", "prior", "loop"):
        g = d[d.set == s]
        L.append(f"| {s} | {len(g)} | {g.her2.mean():.3f} | {g.control.mean():.3f} | {g.contrast.mean():+.3f} | {(g.contrast > 0).mean():.2f} | {spearmanr(g.her2, g.control)[0]:.2f} |")
    b = d[d.set.isin(["binders", "decoys"])]
    y = (b.set == "binders").astype(int).values
    L += ["\n## 2. Benchmark: do the binders stand out, and does the contrast help? (AUROC, 95 % bootstrap interval)\n", "| score | AUROC | interval |", "|---|---|---|"]
    for name in ("her2", "control", "contrast"):
        x = b[name].values
        a = [roc_auc_score(y[i], x[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(1000)) if y[i].min() != y[i].max()]
        L.append(f"| {name} | {roc_auc_score(y, x):.2f} | [{np.percentile(a, 2.5):.2f}, {np.percentile(a, 97.5):.2f}] |")
    g = d[d.set.isin(["prior", "loop"])].copy()
    edges = np.quantile(g.heavy_atoms, [1 / 3, 2 / 3])
    g["bin"] = np.digitize(g.heavy_atoms.values, edges)

    def gain(col, frame):
        gains, weights = [], []
        for _, k in frame.groupby("bin"):
            a, c = k[k.set == "loop"][col], k[k.set == "prior"][col]
            if len(a) >= 4 and len(c) >= 4:
                gains.append(a.mean() - c.mean())
                weights.append(min(len(a), len(c)))
        return np.average(gains, weights=weights) if gains else float("nan")

    L += ["\n## 3. Generated molecules: what the loop gained in Boltz-2 probability (size-matched: loop - prior in 3 heavy-atom bins; bootstrap interval over molecules)\n",
          "| quantity | loop - prior | 95 % interval |", "|---|---|---|"]
    for col in ("her2", "control", "contrast"):
        est = gain(col, g)
        boots = [gain(col, g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(500)]
        L.append(f"| {col} | {est:+.3f} | [{np.nanpercentile(boots, 2.5):+.3f}, {np.nanpercentile(boots, 97.5):+.3f}] |")
    L.append(f"\nHeavy atoms (mean): " + ", ".join(f"{s} {d[d.set == s].heavy_atoms.mean():.1f}" for s in ("binders", "decoys", "prior", "loop")) + ".\n")
    path = os.path.join(gen_dir, "report_gen.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def report_bench():
    """AUROC of the binder probability (binders above decoys) per condition, and the Spearman of the probability with the measured potency among the binders."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    mols = pd.read_csv(os.path.join(OUT, "molecules.csv"))
    r = pd.read_csv(os.path.join(OUT, "results.csv"))
    wide = r.pivot(index="smiles", columns="condition", values="prob")
    wide["default"] = mols.set_index("smiles").prob_default
    info = mols.set_index("smiles")
    rng = np.random.default_rng(0)
    lines = ["# Boltz-2 on the HER2 benchmark with another protein\n",
             f"{len(mols)} molecules ({int((mols.source == 'active').sum())} binders, {int((mols.source != 'active').sum())} decoys). AUROC of the binder probability, 95 % bootstrap interval; "
             "potency = Spearman with the measured pChEMBL among the binders.\n",
             "| condition | n | AUROC | interval | AUROC size removed | potency Spearman (binders) | mean prob binders | mean prob decoys | Spearman with the default labels |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in wide.columns:
        ok = wide[c].dropna()
        y = (info.loc[ok.index, "source"] == "active").astype(int).values
        if len(y) == 0 or y.min() == y.max():
            continue
        x = ok.values
        aucs = []
        for _ in range(1000):
            i = rng.integers(0, len(x), len(x))
            if y[i].min() != y[i].max():
                aucs.append(roc_auc_score(y[i], x[i]))
        size = info.loc[ok.index, "heavy_atoms"].values.astype(float)
        resid = x - np.polyval(np.polyfit(size, x, 1), size)
        act = info.loc[ok.index].source == "active"
        pot = spearmanr(x[act.values], info.loc[ok.index].pchembl[act].values)[0]
        both = wide[[c, "default"]].dropna() if c != "default" else None
        agree = f"{spearmanr(both.iloc[:, 0], both.iloc[:, 1])[0]:.2f}" if both is not None else "-"
        lines.append(f"| {c} | {len(ok)} | {roc_auc_score(y, x):.2f} | [{np.percentile(aucs, 2.5):.2f}, {np.percentile(aucs, 97.5):.2f}] | {roc_auc_score(y, resid):.2f} | "
                     f"{pot:.2f} | {x[y == 1].mean():.3f} | {x[y == 0].mean():.3f} | {agree} |")
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select(int(sys.argv[2]) if len(sys.argv) > 2 else 24)
    elif cmd == "run":
        run(sys.argv[2:])
    elif cmd == "select_bench":
        select_bench()
    elif cmd == "select_gen":
        select_gen()
    elif cmd == "report_gen":
        report_gen()
    elif cmd == "select_bz":
        select_bz()
    elif cmd == "select_nb":
        select_nb()
    elif cmd == "report_bz":
        report_bz()
    elif cmd == "report_bench":
        report_bench()
    elif cmd == "report":
        report(sys.argv[2] if len(sys.argv) > 2 else "default")
