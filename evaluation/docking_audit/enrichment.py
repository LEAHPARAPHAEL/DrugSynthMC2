"""Can Vina tell known HER2 binders from property-matched decoys? (the receptor of `her2`, i.e. 3PP0; added 2026-12-08)

DUD-E has no HER2 set, so the benchmark is built here, DUD-E style:

  actives  ChEMBL HER2 (CHEMBL1824) small molecules from binding assays with pChEMBL >= 7 (median per molecule, standardized like
           the other benchmarks, at most `--per-scaffold` per Murcko scaffold so one series does not dominate);
  weak     the same assays, pChEMBL < 5.5: measured on HER2 and found weak (a harder, same-chemistry negative class);
  decoys   ZINC molecules from the DUD-E decoy files of kinase targets (`--decoy-targets`, matched there to kinase inhibitors, so
           their size / logP / polarity range is the one of kinase inhibitors), re-matched here one per active on molecular weight,
           logP, H-bond donors and acceptors, rotatable bonds and net charge (greedy nearest neighbour, no replacement), and kept
           only if their ECFP4 Tanimoto to every ChEMBL HER2 ligand is below `--max-similarity`.

    python -m evaluation.docking_audit.enrichment prepare --out result/docking_audit/her2_enrichment [--n 100]
    python -m evaluation.surrogates.label_oracles --molecules <out>/molecules.csv --oracle vina --protein her2 --per-source 100 --workers 1 --out <out>
    python -m evaluation.docking_audit.enrichment compare --dir <out>
    python -m evaluation.docking_audit.enrichment boltz --dir <out> --boltz <folder with pred_boltz2.csv>      (Boltz-2, see evaluation/surrogates/boltz2.py)

`compare` reports AUROC (bootstrap 95 % interval) of -Vina affinity for actives vs decoys and actives vs weak, next to the controls
heavy atoms / molecular weight / logP, the actives' share in the best tenth, the share of positive (no-pose) affinities, the
Spearman correlation of -affinity with pChEMBL (actives + weak, with and without size removed) and the results per scaffold-free
subsets (size terciles). Positive controls against which to read the numbers: a perfect oracle gives AUROC 1, a size-only oracle
is shown by the controls.
"""

import argparse
import csv
import json
import os
import random
import urllib.request

import numpy as np

CHEMBL_TARGET = "CHEMBL1824"
DUDE_URL = "https://dude.docking.org/targets/{target}/decoys_final.ism"
DECOY_TARGETS = ("egfr", "vgfr2", "kit", "abl1", "src", "lck", "jak2", "met")


def descriptors(mol):
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    return [Descriptors.MolWt(mol), Crippen.MolLogP(mol), Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol), sum(a.GetFormalCharge() for a in mol.GetAtoms())]


def fingerprints(mols):
    from rdkit.Chem import AllChem
    return [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols]


def prepare(args):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from evaluation.surrogates.dude import clean, fetch
    from evaluation.surrogates.finetune.data import build, download
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    raw = download(CHEMBL_TARGET, os.path.join(args.out, "chembl_her2_raw.json"))
    ligands = build(raw, os.path.join(args.out, "chembl_her2.csv"))
    for r in ligands:
        r["pchembl"] = float(r["pchembl"])
    rng.shuffle(ligands)
    actives, per_scaffold = [], {}
    for r in ligands:
        if r["pchembl"] >= 7.0 and per_scaffold.get(r["scaffold"], 0) < args.per_scaffold and len(actives) < args.n:
            actives.append(r)
            per_scaffold[r["scaffold"]] = per_scaffold.get(r["scaffold"], 0) + 1
    weak = [r for r in ligands if r["pchembl"] < 5.5][: args.n_weak]
    print(f"ChEMBL HER2 ligands {len(ligands)}: potent (>= 7) {sum(r['pchembl'] >= 7 for r in ligands)}, weak (< 5.5) "
          f"{sum(r['pchembl'] < 5.5 for r in ligands)}; selected {len(actives)} actives, {len(weak)} weak")

    known = fingerprints([Chem.MolFromSmiles(r["smiles"]) for r in ligands])
    pool, seen = [], set()
    for target in args.decoy_targets:
        path = fetch(DUDE_URL.format(target=target), os.path.join(args.out, f"{target}_decoys_final.ism"))
        lines = [l.split() for l in open(path) if l.strip()]
        rng.shuffle(lines)
        for fields in lines[: args.pool_per_target]:
            smiles = clean(fields[0])
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None or smiles in seen or not 10 <= mol.GetNumHeavyAtoms() <= 60:
                continue
            seen.add(smiles)
            pool.append((smiles, mol, fields[-1]))
    fps = fingerprints([m for _, m, _ in pool])
    far = [max(DataStructs.BulkTanimotoSimilarity(fp, known)) < args.max_similarity for fp in fps]
    pool = [p for p, ok in zip(pool, far) if ok]
    print(f"decoy pool {len(pool)} (after the similarity filter)")
    pool_desc = np.array([descriptors(m) for _, m, _ in pool])
    active_desc = np.array([descriptors(Chem.MolFromSmiles(r["smiles"])) for r in actives])
    scale = active_desc.std(axis=0) + 1e-6
    used, decoys = set(), []
    for d in active_desc:
        distance = (np.abs(pool_desc - d) / scale).sum(axis=1)
        distance[list(used)] = np.inf
        j = int(np.argmin(distance))
        used.add(j)
        decoys.append(pool[j])
    rows = []
    for name, items in (("active", actives), ("weak", weak)):
        for r in items:
            mol = Chem.MolFromSmiles(r["smiles"])
            rows.append({"smiles": r["smiles"], "source": name, "id": "", "pchembl": r["pchembl"], "heavy_atoms": mol.GetNumHeavyAtoms(),
                         "mol_weight": round(Descriptors.MolWt(mol), 2), "logp": round(descriptors(mol)[1], 2)})
    for smiles, mol, ident in decoys:
        rows.append({"smiles": smiles, "source": "decoy", "id": ident, "pchembl": "", "heavy_atoms": mol.GetNumHeavyAtoms(),
                     "mol_weight": round(Descriptors.MolWt(mol), 2), "logp": round(descriptors(mol)[1], 2)})
    with open(os.path.join(args.out, "molecules.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} molecules -> {args.out}/molecules.csv")


def compare(args):
    from evaluation.surrogates.compare import auroc, bootstrap, fmt, partial_spearman, read, spearman
    d = args.dir
    meta = {m["smiles"]: m for m in read(os.path.join(d, "molecules.csv"))}
    labels = read(os.path.join(d, "labels_vina_her2.csv"))
    failed = sum(float(r["raw"]) >= 100 for r in labels)
    vina = {r["smiles"]: -float(r["raw"]) for r in labels if float(r["raw"]) < 100}
    lines = [f"# HER2 (3PP0 receptor): can Vina separate known binders from decoys?", "",
             f"{len(vina)} molecules docked ({failed} failures dropped): " +
             ", ".join(f"{n} {sum(meta[s]['source'] == n for s in vina)}" for n in ("active", "weak", "decoy")), ""]
    summary = {}

    def block(name, scores, positive, negative):
        smiles = [s for s in scores if meta[s]["source"] in (positive, negative)]
        y = np.array([meta[s]["source"] == positive for s in smiles])
        x = np.array([scores[s] for s in smiles])
        est = bootstrap(auroc, x, y)
        top = max(1, len(x) // 10)
        hits = int(y[np.argsort(-x)[:top]].sum())
        summary[f"{name} | {positive} vs {negative}"] = {"n": len(x), "auroc": est}
        return f"| {name} | {positive} vs {negative} | {len(x)} | {fmt(est)[1:]} | {hits} of {top} |"

    lines += ["AUROC for ranking the first group above the second (0.5 = chance). Last column: first-group molecules among the best-scored tenth.", "",
              "| score | comparison | molecules | AUROC | top tenth |", "|---|---|---|---|---|"]
    controls = {"heavy atoms": {s: float(m["heavy_atoms"]) for s, m in meta.items()},
                "molecular weight": {s: float(m["mol_weight"]) for s, m in meta.items()},
                "logP": {s: float(m["logp"]) for s, m in meta.items()}}
    for pos, neg in (("active", "decoy"), ("active", "weak")):
        lines.append(block("Vina (-affinity)", vina, pos, neg))
        for name, table in controls.items():       # the controls on the SAME molecules as Vina
            lines.append(block(name + " (control)", {s: table[s] for s in vina}, pos, neg))
    # Does Vina beat size? (1) AUROC inside size terciles of the active + decoy molecules; (2) the same after removing the part of the
    # affinity that a linear fit on heavy atoms explains.
    ad = [s for s in vina if meta[s]["source"] in ("active", "decoy")]
    sz = np.array([float(meta[s]["heavy_atoms"]) for s in ad])
    va = np.array([vina[s] for s in ad])
    ya = np.array([meta[s]["source"] == "active" for s in ad])
    edges = np.quantile(sz, [1 / 3, 2 / 3])
    tercile = np.digitize(sz, edges)
    lines += ["", "Binders vs decoys at the same size (does Vina beat the size heuristic?):", "",
              "| subset | molecules (binders) | Vina AUROC |", "|---|---|---|"]
    for t, label in enumerate(("small", "medium", "large")):
        m = tercile == t
        if m.sum() >= 15 and ya[m].any() and (~ya[m]).any():
            est = bootstrap(auroc, va[m], ya[m])
            lines.append(f"| {label}: {int(sz[m].min())}-{int(sz[m].max())} heavy atoms | {int(m.sum())} ({int(ya[m].sum())}) | {fmt(est)[1:]} |")
            summary[f"vina tercile {label}"] = {"n": int(m.sum()), "auroc": est}
    slope = np.polyfit(sz, va, 1)
    residual = va - np.polyval(slope, sz)
    est = bootstrap(auroc, residual, ya)
    lines.append(f"| all, size removed by a linear fit | {len(ad)} ({int(ya.sum())}) | {fmt(est)[1:]} |")
    summary["vina size removed"] = {"n": len(ad), "auroc": est}
    ok = [s for s in vina if meta[s]["source"] != "decoy"]
    pchembl = np.array([float(meta[s]["pchembl"]) for s in ok])
    v = np.array([vina[s] for s in ok])
    size = np.array([float(meta[s]["heavy_atoms"]) for s in ok])
    lines += ["", f"Potency (actives + weak, n = {len(ok)}): Spearman of -affinity with pChEMBL " + fmt(bootstrap(spearman, v, pchembl))[1:] +
              "; with size removed " + fmt(bootstrap(partial_spearman, v, pchembl, size))[1:] +
              "; pChEMBL against size " + fmt(bootstrap(spearman, pchembl, size))[1:]]
    pos = sum(vina[s] < 0 for s in vina)
    by = {n: np.median([vina[s] for s in vina if meta[s]["source"] == n]) for n in ("active", "weak", "decoy")}
    lines += ["", f"Vina positive (no favourable pose) affinities: {pos} of {len(vina)}. Median -affinity (kcal/mol): " +
              ", ".join(f"{n} {m:.2f}" for n, m in by.items()) + "."]
    summary["potency_spearman"] = bootstrap(spearman, v, pchembl)
    open(os.path.join(d, "report.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1, default=list)
    print("\n".join(lines))


def compare_boltz(args):
    """Boltz-2 (binder probability, predicted pIC50) against the same controls as Vina, on the molecules both have scored."""
    from evaluation.surrogates.compare import auroc, bootstrap, fmt, read
    d = args.dir
    meta = {m["smiles"]: m for m in read(os.path.join(d, "molecules.csv"))}
    preds = {r["smiles"]: r for r in read(os.path.join(args.boltz, "pred_boltz2.csv"))}
    vina = {r["smiles"]: -float(r["raw"]) for r in read(os.path.join(d, "labels_vina_her2.csv")) if float(r["raw"]) < 100}
    smiles = [s for s in preds if s in meta and meta[s]["source"] in ("active", "decoy")]
    both = [s for s in smiles if s in vina]
    y = np.array([meta[s]["source"] == "active" for s in smiles])
    lines = ["# HER2 (3PP0 kinase domain): can Boltz-2 separate known binders from decoys?", "",
             f"{len(smiles)} molecules with a Boltz-2 prediction ({int(y.sum())} binders, {int((~y).sum())} decoys); {len(both)} of them also docked with Vina.", "",
             "AUROC for ranking binders above decoys (0.5 = chance), 95 % bootstrap interval.", "",
             "| score | molecules | AUROC |", "|---|---|---|"]
    summary = {}

    def row(name, table, subset):
        yy = np.array([meta[s]["source"] == "active" for s in subset])
        est = bootstrap(auroc, np.array([table[s] for s in subset]), yy)
        summary[name] = {"n": len(subset), "auroc": est}
        lines.append(f"| {name} | {len(subset)} | {fmt(est)[1:]} |")

    prob = {s: float(preds[s]["probability"]) for s in smiles}
    pic50 = {s: float(preds[s]["pic50"]) for s in smiles}
    row("Boltz-2 binder probability", prob, smiles)
    row("Boltz-2 predicted pIC50", pic50, smiles)
    for name, key in (("heavy atoms (control)", "heavy_atoms"), ("molecular weight (control)", "mol_weight"), ("logP (control)", "logp")):
        row(name, {s: float(meta[s][key]) for s in smiles}, smiles)
    if both:
        lines += ["", "The same molecules scored by Vina:", "", "| score | molecules | AUROC |", "|---|---|---|"]
        row("Vina (-affinity), same molecules", vina, both)
        row("Boltz-2 binder probability, same molecules", prob, both)
        row("Boltz-2 predicted pIC50, same molecules", pic50, both)
    size = np.array([float(meta[s]["heavy_atoms"]) for s in smiles])
    lines += ["", "Size removed (residual of a linear fit on heavy atoms):", "", "| score | molecules | AUROC |", "|---|---|---|"]
    for name, table in (("Boltz-2 binder probability", prob), ("Boltz-2 predicted pIC50", pic50)):
        values = np.array([table[s] for s in smiles])
        residual = values - np.polyval(np.polyfit(size, values, 1), size)
        est = bootstrap(auroc, residual, y)
        summary[name + " size removed"] = {"n": len(smiles), "auroc": est}
        lines.append(f"| {name} | {len(smiles)} | {fmt(est)[1:]} |")
    corr = np.corrcoef(size, [prob[s] for s in smiles])[0, 1]
    lines += ["", f"Pearson correlation of the binder probability with heavy atoms: {corr:.2f}. "
              f"Median probability: binders {np.median([prob[s] for s in smiles if meta[s]['source'] == 'active']):.2f}, "
              f"decoys {np.median([prob[s] for s in smiles if meta[s]['source'] == 'decoy']):.2f}."]
    open(os.path.join(args.boltz, "report.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(args.boltz, "summary.json"), "w"), indent=1, default=list)
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", default="result/docking_audit/her2_enrichment")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--n-weak", type=int, default=40)
    p.add_argument("--per-scaffold", type=int, default=3)
    p.add_argument("--decoy-targets", nargs="+", default=list(DECOY_TARGETS))
    p.add_argument("--pool-per-target", type=int, default=3000)
    p.add_argument("--max-similarity", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=prepare)
    c = sub.add_parser("compare")
    c.add_argument("--dir", default="result/docking_audit/her2_enrichment")
    c.set_defaults(func=compare)
    b = sub.add_parser("boltz")
    b.add_argument("--dir", default="result/docking_audit/her2_enrichment")
    b.add_argument("--boltz", default="result/docking_audit/her2_enrichment/boltz2_80", help="folder with pred_boltz2.csv (from evaluation.surrogates.boltz2 collect)")
    b.set_defaults(func=compare_boltz)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
