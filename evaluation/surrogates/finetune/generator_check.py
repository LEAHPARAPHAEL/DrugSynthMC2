"""How do models trained on ChEMBL androgen-receptor ligands behave on the GENERATOR's molecules (the search's real input)?

    cd /home/raph/dsmc && ~/.cache/dsmc-benchmark/env-balm/bin/python -m evaluation.surrogates.finetune.generator_check

Trains the three best candidates of run.py on all the ligands (train + test split of seed 0, validation split for early stopping),
once without and once with decoys, then predicts the 599 benchmark molecules. Reports how far these molecules are from the training
ligands (nearest-neighbour Tanimoto, against the same figure for held-out ChEMBL ligands), whether the models agree with each other
there (they all fit the same data; disagreement means the ranking on this chemistry is not determined by the data), their
dependence on molecular size, and, for reference only (Vina is not the truth), the correlation with the docking scores.
"""

import csv
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evaluation", "surrogates"))

from evaluation.surrogates.compare import rankdata, read   # noqa: E402
from evaluation.surrogates.finetune import data as D        # noqa: E402
from evaluation.surrogates.finetune.run import DECOY_PKD, Context, ecfp   # noqa: E402


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def nearest_tanimoto(queries, reference):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in reference]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(q)), ref)) for q in queries])


def main():
    import torch
    from sklearn.ensemble import RandomForestRegressor
    out_dir = os.path.join(ROOT, "result/surrogates/finetune")
    rows = D.load_ligands(os.path.join(out_dir, "ar_ligands.csv"))
    train, val, test = D.split(rows, 0)
    fit_rows = train + test
    decoy_pool, _ = D.load_decoys(os.path.join(ROOT, "result/surrogates/dude"), os.path.join(ROOT, "result/surrogates/dude_large"))
    val_decoys, train_decoys = decoy_pool[-200:], decoy_pool[:-200]
    mols = read(os.path.join(ROOT, "result/surrogates/molecules.csv"))
    gen = [m["smiles"] for m in mols]
    ctx = Context("cuda" if torch.cuda.is_available() else "cpu")
    preds = {}
    for use_decoys in (0, 1):
        smiles = [r["smiles"] for r in fit_rows] + (train_decoys[:len(fit_rows)] if use_decoys else [])
        pkd = [r["pchembl"] for r in fit_rows] + ([DECOY_PKD] * len(fit_rows) if use_decoys else [])
        vs = [r["smiles"] for r in val] + (val_decoys if use_decoys else [])
        vp = [r["pchembl"] for r in val] + ([DECOY_PKD] * len(val_decoys) if use_decoys else [])
        tag = "+decoys" if use_decoys else ""
        rf = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=0).fit(ecfp(smiles), pkd)
        preds["rf_ecfp" + tag] = rf.predict(ecfp(gen))
        for kind in ("chemberta", "balm_ft"):
            net = ctx.make(kind, 0)
            ctx.fit(net, kind, (smiles, pkd), (vs, vp), 0)
            preds[kind + tag] = ctx.predict(net, gen)
            del net
            torch.cuda.empty_cache()
    with open(os.path.join(out_dir, "generator_predictions.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "source"] + list(preds))
        for i, m in enumerate(mols):
            writer.writerow([m["smiles"], m["source"]] + [round(float(preds[k][i]), 3) for k in preds])

    size = np.array([int(m["heavy_atoms"]) for m in mols], float)
    lines = ["# Models trained on ChEMBL AR ligands, applied to the generator's molecules", ""]
    held_out = [r["smiles"] for r in val][:200]
    near_gen = nearest_tanimoto(gen, [r["smiles"] for r in fit_rows])
    near_val = nearest_tanimoto(held_out, [r["smiles"] for r in fit_rows])
    lines += [f"Nearest-neighbour Tanimoto (ECFP4) to the {len(fit_rows)} training ligands: generator molecules median {np.median(near_gen):.2f} "
              f"(share above 0.4: {np.mean(near_gen > 0.4):.0%}); held-out ChEMBL ligands of other scaffolds median {np.median(near_val):.2f} "
              f"(share above 0.4: {np.mean(near_val > 0.4):.0%}).", ""]
    names = list(preds)
    lines += ["| model | predicted pKd (mean, sd) | Spearman with heavy atoms |", "|---|---|---|"]
    for k in names:
        lines.append(f"| {k} | {preds[k].mean():.2f}, {preds[k].std():.2f} | {spearman(preds[k], size):+.2f} |")
    lines += ["", "Agreement between models on the generator molecules (Spearman):", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for a in names:
        lines.append(f"| {a} | " + " | ".join(f"{spearman(preds[a], preds[b]):+.2f}" for b in names) + " |")
    vina_path = os.path.join(ROOT, "result/surrogates/labels_vina_ar.csv")
    if os.path.exists(vina_path):
        vina = {r["smiles"]: -float(r["raw"]) for r in read(vina_path) if float(r["raw"]) < 1000}
        idx = [i for i, m in enumerate(mols) if m["smiles"] in vina]
        v = np.array([vina[mols[i]["smiles"]] for i in idx])
        lines += ["", f"For reference only (Vina is not the truth), Spearman with -Vina affinity on the {len(idx)} docked molecules: " +
                  ", ".join(f"{k} {spearman(preds[k][idx], v):+.2f}" for k in names)]
    text = "\n".join(lines)
    open(os.path.join(out_dir, "generator_check.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
