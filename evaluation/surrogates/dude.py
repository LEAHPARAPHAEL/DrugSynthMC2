"""Second benchmark: can the scorers tell known binders from property-matched decoys? (experimental ground truth)

DUD-E (Mysinger et al., J Med Chem 2012, dude.docking.org) gives, for the androgen receptor (`andr`), 269 ChEMBL actives and
14 350 decoys that match the actives' size, logP, charge, H-bond donors / acceptors and rotatable bonds but not their
topology. Because the decoys are property-matched, a score that only learned "bigger = better" (or "smaller = better",
as Vina does in our box) cannot separate the two groups, so the AUROC measures real discrimination. HER2 (`erbb2`) is NOT in DUD-E.

    python -m evaluation.surrogates.dude prepare --out result/surrogates/dude [--n 40] [--target andr]
    ... label_oracles.py --molecules result/surrogates/dude/molecules.csv --oracle vina --protein ar --per-source 40 --out result/surrogates/dude
    ... predict_balm.py --molecules ... --sequences result/surrogates/dude/sequences.json --out result/surrogates/dude/pred_balm.csv
    python -m evaluation.surrogates.dude compare --dir result/surrogates/dude

Molecules are neutralized (DUD-E gives protonated forms), largest fragment, stereochemistry KEPT (it matters for steroids),
canonical SMILES; the same string goes to Vina (through scrub.py, as in the search) and to BALM.
Caveat: BALM's BindingDB training data may contain some of these ligands; `compare` counts the exact overlaps it can see
in the released BALM benchmark subset (13 AR ligands).
"""

import argparse
import csv
import json
import os
import random
import urllib.request

import numpy as np

URL = "https://dude.docking.org/targets/{target}/{kind}_final.ism"
BALM_BINDINGDB = "https://huggingface.co/datasets/BALM/BALM-benchmark/resolve/main/BindingDB_filtered/data.csv"


def fetch(url, path):
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=120) as response, open(path, "wb") as handle:
            handle.write(response.read())
    return path


def clean(smiles):
    """Neutral, largest fragment, stereo kept, canonical; None if RDKit rejects it or an element is outside the generator's set."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
    mol = rdMolStandardize.Uncharger().uncharge(mol)
    # a charge may remain only as a nitro / N-oxide pair (a charged atom next to one of the opposite charge); a quaternary
    # ammonium or any other permanent charge is rejected, as in preprocessing.standardize
    for atom in mol.GetAtoms():
        charge = atom.GetFormalCharge()
        if charge and not any(n.GetFormalCharge() == -charge for n in atom.GetNeighbors()):
            return None
    return Chem.MolToSmiles(mol)


def prepare(args):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    for kind, label in (("actives", "active"), ("decoys", "decoy")):
        path = fetch(URL.format(target=args.target, kind=kind), os.path.join(args.out, f"{args.target}_{kind}_final.ism"))
        pool = [line.split() for line in open(path) if line.strip()]
        rng.shuffle(pool)
        kept = []
        wanted = args.n if kind == "actives" else (args.n_decoys or args.n)
        for fields in pool:
            smiles = clean(fields[0])
            if smiles and 10 <= Chem.MolFromSmiles(smiles).GetNumHeavyAtoms() <= 60 and smiles not in {k[0] for k in kept}:
                kept.append((smiles, fields[-1]))
            if len(kept) == wanted:
                break
        for smiles, ident in kept:
            mol = Chem.MolFromSmiles(smiles)
            rows.append({"smiles": smiles, "source": label, "id": ident, "heavy_atoms": mol.GetNumHeavyAtoms(),
                         "mol_weight": round(Descriptors.MolWt(mol), 2), "logp": round(Descriptors.MolLogP(mol), 2)})
    with open(os.path.join(args.out, "molecules.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    seqs = json.load(open(os.path.join(os.path.dirname(args.out.rstrip("/")), "sequences.json")))
    json.dump({"ar": seqs["ar"]}, open(os.path.join(args.out, "sequences.json"), "w"))
    print(f"{len(rows)} molecules -> {args.out}/molecules.csv")


# ------------------------------------------------------------------ comparison

def compare(args):
    from evaluation.surrogates.compare import auroc, bootstrap, fmt, read
    from rdkit import Chem
    d = args.dir
    mols = read(os.path.join(d, "molecules.csv"))
    meta = {m["smiles"]: m for m in mols}
    balm = {r["smiles"]: float(r["pkd"]) for r in read(os.path.join(d, args.balm)) if r["protein"] == "ar"}
    vina_path = os.path.join(d, args.vina)
    vina = {r["smiles"]: -float(r["raw"]) for r in read(vina_path) if float(r["raw"]) < 1000} if os.path.exists(vina_path) else {}
    lines = [f"# DUD-E androgen receptor: actives versus property-matched decoys (BALM file: {args.balm})", ""]
    summary = {}

    def block(name, smiles, scores):
        active = np.array([meta[s]["source"] == "active" for s in smiles])
        s = np.array([scores[x] for x in smiles])
        est = bootstrap(auroc, s, active)
        top = max(1, len(s) // 10)
        hits = int(active[np.argsort(-s)[:top]].sum())
        summary[name] = {"n": len(s), "actives": int(active.sum()), "auroc": est, "top10pct_actives": hits, "top10pct_size": top}
        return f"| {name} | {len(s)} ({int(active.sum())} actives) | {fmt(est)[1:]} | {hits} of {top} |"

    lines += ["AUROC for ranking actives above decoys (0.5 = chance). Last column: actives among the best-scored tenth of the molecules "
              "(by chance: the actives' share of the set).", "",
              "| score | molecules | AUROC | actives in the top tenth |", "|---|---|---|---|"]
    both = [s for s in meta if s in balm and (not vina or s in vina)] if vina else [s for s in meta if s in balm]
    lines.append(block("BALM pKd", [s for s in meta if s in balm], balm))
    if vina:
        lines.append(block("Vina (-affinity)", [s for s in meta if s in vina], vina))
        if len(both) < len(meta):
            lines.append(block("BALM pKd (same molecules as Vina)", [s for s in both if s in vina], balm))
    for name, key in (("heavy atoms", "heavy_atoms"), ("molecular weight", "mol_weight"), ("logP", "logp")):
        lines.append(block(name + " (control)", list(meta), {s: float(meta[s][key]) for s in meta}))
    if vina:
        sub = [s for s in meta if s in vina]
        pos = sum(1 for s in sub if vina[s] < 0)
        lines += ["", f"Vina gave a positive (unfavourable) affinity to {pos} of {len(sub)} molecules."]
    # overlap with BALM's released BindingDB subset
    path = fetch(BALM_BINDINGDB, os.path.join(d, "balm_bindingdb.csv"))
    from rdkit.Chem import inchi
    keys = {}
    for r in read(path):
        m = Chem.MolFromSmiles(r["Drug"])
        if m is not None:
            keys[inchi.MolToInchiKey(m)[:14]] = r["Target_ID"]
    overlap = [s for s in meta if inchi.MolToInchiKey(Chem.MolFromSmiles(s))[:14] in keys]
    lines += ["", f"{len(overlap)} of {len(meta)} benchmark molecules ({sum(meta[s]['source'] == 'active' for s in overlap)} actives) appear in BALM's released BindingDB subset "
              "(same connectivity; only a lower bound on what it saw in training)."]
    open(os.path.join(d, args.out), "w").write("\n".join(lines))
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1, default=list)
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", default="result/surrogates/dude")
    p.add_argument("--target", default="andr")
    p.add_argument("--n", type=int, default=40, help="actives (and decoys unless --n-decoys)")
    p.add_argument("--n-decoys", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("--dir", default="result/surrogates/dude")
    c.add_argument("--balm", default="pred_balm.csv")
    c.add_argument("--vina", default="labels_vina_ar.csv")
    c.add_argument("--out", default="report.md")
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else compare(args)
