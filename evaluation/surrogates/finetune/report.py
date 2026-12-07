"""Summarize `results.csv` of run.py: mean and standard deviation over the seeds, per model / training size / decoys.

    python -m evaluation.surrogates.finetune.report --dir result/surrogates/finetune
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

ORDER = ["zero_shot", "balm_proj", "balm_proj_hi", "balm_ft", "chemberta", "scratch", "rf_ecfp", "ridge_balm", "size"]
LABEL = {"zero_shot": "BALM zero-shot", "balm_proj": "BALM, projection only (paper protocol)", "balm_proj_hi": "BALM, projection only, higher lr", "balm_ft": "BALM fine-tuned", "chemberta": "ChemBERTa, no BindingDB",
         "scratch": "same network, random init", "rf_ecfp": "random forest on ECFP4", "ridge_balm": "ridge on frozen BALM embedding",
         "size": "heavy atoms (control)"}
METRICS = [("spearman", "Spearman (test ligands)"), ("auroc_decoys", "AUROC potent vs decoys"), ("auroc_weak", "AUROC potent vs weak")]


def size_control(seeds, directory):
    """The heavy-atom count as a predictor, on the same test sets (no training)."""
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    from rdkit import Chem
    from evaluation.surrogates.compare import auroc, rankdata
    from evaluation.surrogates.finetune import data as D
    rows = D.load_ligands(os.path.join(directory, "ar_ligands.csv"))
    _, test_decoys = D.load_decoys("result/surrogates/dude", "result/surrogates/dude_large")
    dec = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in test_decoys], float)
    out = []
    for seed in seeds:
        _, _, test = D.split(rows, seed)
        size = np.array([r["heavy_atoms"] for r in test], float)
        y = np.array([r["pchembl"] for r in test])
        pot, weak = y >= D.ACTIVE, y < D.WEAK
        out.append({"spearman": float(np.corrcoef(rankdata(size), rankdata(y))[0, 1]),
                    "auroc_decoys": auroc(np.r_[size[pot], dec], np.r_[np.ones(pot.sum(), bool), np.zeros(len(dec), bool)]),
                    "auroc_weak": auroc(np.r_[size[pot], size[weak]], np.r_[np.ones(pot.sum(), bool), np.zeros(weak.sum(), bool)])})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="result/surrogates/finetune")
    args = parser.parse_args()
    rows = list(csv.DictReader(open(os.path.join(args.dir, "results.csv"))))
    cell = defaultdict(lambda: defaultdict(list))
    seeds = sorted({int(r["seed"]) for r in rows})
    def size_of(r):
        n = int(r["n_train"])
        return n if n in (50, 100, 300, 1000) else 0          # 0 = all of the training split (its size differs a little per seed)
    for r in rows:
        for m, _ in METRICS:
            cell[(r["model"], int(r["decoys"]), size_of(r))][m].append(float(r[m]))
    sizes = sorted({size_of(r) for r in rows if r["model"] != "zero_shot"}, key=lambda n: n or 10 ** 9)
    lines = [f"# Fine-tuning test: androgen receptor (seeds {seeds}, mean +- sd over the seeds)", ""]
    zero = cell.get(("zero_shot", 0, 0))
    ctrl = size_control(seeds, args.dir)

    def fmt(values):
        return f"{np.mean(values):.2f} +- {np.std(values):.2f}"

    for decoys in (0, 1):
        if not any(k[1] == decoys and k[0] != "zero_shot" for k in cell):
            continue
        lines += [f"## Training data: {'ligands + the same number of DUD-E decoys (pKd 4)' if decoys else 'ChEMBL ligands only'}", ""]
        for m, title in METRICS:
            lines += [f"**{title}**", "", "| model | " + " | ".join(f"n = {n}" if n else "all (about 1 800)" for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
            for model in ORDER:
                if model == "zero_shot" and zero:
                    lines.append(f"| {LABEL[model]} | " + " | ".join([fmt(zero[m])] * len(sizes)) + " |")
                elif model == "size":
                    lines.append(f"| {LABEL[model]} | " + " | ".join([fmt([c[m] for c in ctrl])] * len(sizes)) + " |")
                elif (model, decoys, sizes[0]) in cell:
                    lines.append(f"| {LABEL[model]} | " + " | ".join(fmt(cell[(model, decoys, n)][m]) if (model, decoys, n) in cell else "-" for n in sizes) + " |")
            lines.append("")
    text = "\n".join(lines)
    open(os.path.join(args.dir, "report.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
