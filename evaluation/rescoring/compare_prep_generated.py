"""Uni-Dock scores of the generated molecules under two ligand preparations (added 2026-12-10).

    python -m evaluation.rescoring.compare_prep_generated --dir result/surrogates/her2_3pp0

RDKit (`rescoring_unidock_balance`, ETKDG + MMFF, neutral) against the search's scrub + obabel pipeline
(`rescoring_unidock_prep_scrub`, from `prepare_variants.py --variant scrub`), both docked by Uni-Dock `balance` on the same
molecules; also against the search's own CPU Vina labels (`labels_vina_her2.csv`). Prints Spearman correlations (raw and with
heavy atoms removed), the mean score shift and the molecules scrub protonated.
"""

import argparse
import csv
import os

import numpy as np

from evaluation.rescoring.compare import read
from evaluation.rescoring.compare_unidock import unidock_affinities
from evaluation.surrogates.compare import bootstrap, fmt, partial_spearman, spearman


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    molecules = read(os.path.join(args.dir, "rescoring", "molecules_generated.csv"))
    size = {i: float(m["heavy_atoms"]) for i, m in enumerate(molecules)}
    rdkit = {i: v[0] for i, v in unidock_affinities(os.path.join(args.dir, "rescoring_unidock_balance", "docked")).items()}
    scrub = {i: v[0] for i, v in unidock_affinities(os.path.join(args.dir, "rescoring_unidock_prep_scrub", "docked")).items()}
    changed = {int(r["row"]) for r in read(os.path.join(args.dir, "prep_scrub", "changes.csv")) if r["changed"] == "1"}
    failed = [r["row"] for r in read(os.path.join(args.dir, "prep_scrub", "changes.csv")) if r["status"] != "ok"]
    vina = {}
    index_of = {m["smiles"]: i for i, m in enumerate(molecules)}
    for r in read(os.path.join(args.dir, "labels_vina_her2.csv")):
        if r["smiles"] in index_of and float(r["raw"]) < 100:
            vina[index_of[r["smiles"]]] = -float(r["raw"])
    both = sorted(set(rdkit) & set(scrub))
    print(f"scrub failed on rows {failed}; RDKit embedding failed on {sorted(set(range(len(molecules))) - set(rdkit))}; "
          f"{len(both)} molecules docked under both; scrub changed the protonation of {len(changed & set(both))}")

    def table(a, b, name_a, name_b):
        idx = sorted(set(a) & set(b))
        va, vb, vs = (np.array([t[i] for i in idx]) for t in (a, b, size))
        rho = bootstrap(spearman, va, vb)
        print(f"{name_a} vs {name_b}: n = {len(idx)}, Spearman {fmt(rho)}, size removed {partial_spearman(va, vb, vs):+.2f}, "
              f"mean shift {np.mean(va - vb):+.2f} kcal/mol, sd of the shift {np.std(va - vb):.2f}")
        return idx

    table(scrub, rdkit, "Uni-Dock/scrub", "Uni-Dock/RDKit")
    table(rdkit, vina, "Uni-Dock/RDKit", "search CPU Vina")
    table(scrub, vina, "Uni-Dock/scrub", "search CPU Vina")
    for label, group in (("protonation changed", changed), ("unchanged", set(both) - changed)):
        g = sorted(group & set(both))
        a, b = np.array([scrub[i] for i in g]), np.array([rdkit[i] for i in g])
        print(f"  {label}: n = {len(g)}, mean shift scrub - RDKit {np.mean(a - b):+.2f} kcal/mol, Spearman {spearman(a, b):+.2f}")
    g = sorted(changed & set(vina) & set(scrub) & set(rdkit))
    if len(g) > 3:
        print(f"  protonated molecules with a CPU Vina label (n = {len(g)}): Spearman with CPU Vina: scrub "
              f"{spearman(np.array([scrub[i] for i in g]), np.array([vina[i] for i in g])):+.2f}, RDKit "
              f"{spearman(np.array([rdkit[i] for i in g]), np.array([vina[i] for i in g])):+.2f}")


if __name__ == "__main__":
    main()
