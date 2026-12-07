"""Turn the labels of `variants.py` into the numbers that decide whether a docking setup is usable.

    python -m evaluation.docking_audit.analyse --labels result/docking_audit/dude/labels.csv \
        --molecules result/surrogates/dude/molecules.csv          # actives vs decoys (column `source`)
    python -m evaluation.docking_audit.analyse --labels result/docking_audit/generator/labels.csv   # no classes

Per variant: failed dockings, share of molecules with a POSITIVE best-mode affinity (no favourable pose: a docking that works
gives negative values to ordinary drug-sized ligands), median affinity, Spearman correlation of -affinity with the number of
heavy atoms (the size bias), share of poses whose centroid lies farther than `POCKET_RADIUS` from the steroid pocket centre,
and with classes also AUROC of -affinity for actives against decoys with a bootstrap 95 % interval (and of the size-corrected
residual and of the heavy-atom count alone, the baseline any real signal has to beat).
"""

import argparse
import csv
import math

import numpy as np
from rdkit import Chem

from evaluation.docking_audit.variants import POCKET_RADIUS
from evaluation.surrogates.compare import auroc, bootstrap, rankdata


def spearman(a, b) -> float:
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def analyse(labels: list, classes: dict) -> list:
    rows = []
    for variant in dict.fromkeys(r["variant"] for r in labels):
        sel = {r["smiles"]: r for r in labels if r["variant"] == variant}
        smiles = list(sel)
        affinity = np.array([float(sel[s]["affinity"]) for s in smiles])
        distance = np.array([float(sel[s]["pocket_distance"]) for s in smiles])
        ok = np.isfinite(affinity)
        heavy = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles], float)
        row = {"variant": variant, "n": len(smiles), "failed": int((~ok).sum()), "positive": float((affinity[ok] > 0).mean()),
               "median affinity": float(np.median(affinity[ok])), "size correlation": spearman(-affinity[ok], heavy[ok]),
               "off pocket": float((distance[ok] > POCKET_RADIUS).mean())}
        if classes:
            active = np.array([classes[s] == "active" for s in smiles])
            for name, score in (("AUROC", -affinity), ("AUROC size-corrected", None), ("AUROC heavy atoms only", heavy)):
                if score is None:
                    design = np.c_[np.ones(ok.sum()), heavy[ok]]
                    coef = np.linalg.lstsq(design, affinity[ok], rcond=None)[0]
                    score = np.full(len(smiles), np.nan)
                    score[ok] = -(affinity[ok] - design @ coef)
                est = bootstrap(auroc, score[ok], active[ok])
                row[name] = est
            row["positive actives"] = float((affinity[ok & active] > 0).mean())
            row["median actives"] = float(np.median(affinity[ok & active]))
            row["median decoys"] = float(np.median(affinity[ok & ~active]))
        rows.append(row)
    return rows


def table(rows: list) -> str:
    classes = "AUROC" in rows[0]
    head = ["variant", "n", "failed", "positive affinity", "median affinity", "size corr. (-aff vs heavy atoms)", "pose off pocket"]
    if classes:
        head += ["median actives / decoys", "positive actives", "AUROC", "AUROC size-corrected", "AUROC heavy atoms only"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    f = lambda e: f"{e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}]"
    for r in rows:
        cells = [r["variant"], str(r["n"]), str(r["failed"]), f"{r['positive']:.2f}", f"{r['median affinity']:.2f}",
                 f"{r['size correlation']:.2f}", f"{r['off pocket']:.2f}"]
        if classes:
            cells += [f"{r['median actives']:.2f} / {r['median decoys']:.2f}", f"{r['positive actives']:.2f}",
                      f(r["AUROC"]), f(r["AUROC size-corrected"]), f(r["AUROC heavy atoms only"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--labels", required=True)
    parser.add_argument("--molecules", default=None, help="CSV with `smiles` and `source` (active / decoy)")
    parser.add_argument("--out", default=None, help="write the table here as well")
    args = parser.parse_args(argv)
    with open(args.labels, newline="") as f:
        labels = list(csv.DictReader(f))
    classes = {}
    if args.molecules:
        with open(args.molecules, newline="") as f:
            classes = {r["smiles"]: r["source"] for r in csv.DictReader(f)}
    text = table(analyse(labels, classes))
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
