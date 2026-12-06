"""Training / test data of the fine-tuning test: androgen receptor ligands with measured affinities (ChEMBL) and DUD-E decoys.

    python -m evaluation.surrogates.finetune.data --out result/surrogates/finetune      # download + build ar_ligands.csv

ChEMBL target CHEMBL1871 (human androgen receptor), binding assays (assay type B) with a pChEMBL value (Ki / Kd / IC50 / EC50 on a
nM scale, the median per molecule), neutral largest fragment with stereochemistry kept, 10-60 heavy atoms, one row per
connectivity (InChIKey first block). Splits are by Bemis-Murcko scaffold (molecules sharing a scaffold stay together), so a
test molecule is never an analogue of a training molecule with the same ring system.

Two tests per split (see `run.py`): potent ligands (pChEMBL >= 7) against held-out DUD-E decoys, and potent against weak
(pChEMBL < 6) ligands of the same ChEMBL set (no ZINC-versus-ChEMBL style difference that a model could exploit).
"""

import argparse
import csv
import json
import os
import random
import urllib.request

API = ("https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id={target}&pchembl_value__isnull=false"
       "&assay_type=B&limit=1000&offset={offset}")
ACTIVE, WEAK = 7.0, 6.0


def download(target, path):
    if os.path.exists(path):
        return path
    rows, offset = [], 0
    while True:
        with urllib.request.urlopen(API.format(target=target, offset=offset), timeout=120) as response:
            page = json.load(response)
        for a in page["activities"]:
            if a.get("canonical_smiles") and a.get("pchembl_value") and a.get("standard_relation") in ("=", None):
                rows.append({"molecule": a["molecule_chembl_id"], "smiles": a["canonical_smiles"],
                             "pchembl": float(a["pchembl_value"]), "type": a["standard_type"], "assay": a["assay_chembl_id"]})
        offset += 1000
        if not page["page_meta"]["next"]:
            break
    with open(path, "w") as handle:
        json.dump(rows, handle)
    return path


def build(raw_path, out_csv):
    from rdkit import Chem
    from rdkit.Chem import inchi
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from evaluation.surrogates.dude import clean
    by_key = {}
    for a in json.load(open(raw_path)):
        smiles = clean(a["smiles"])
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None or not 10 <= mol.GetNumHeavyAtoms() <= 60:
            continue
        key = inchi.MolToInchiKey(mol)[:14]
        entry = by_key.setdefault(key, {"smiles": smiles, "values": []})
        entry["values"].append(a["pchembl"])
    rows = []
    for key, e in by_key.items():
        values = sorted(e["values"])
        mol = Chem.MolFromSmiles(e["smiles"])
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        rows.append({"smiles": e["smiles"], "pchembl": round(values[len(values) // 2], 3), "n_measurements": len(values),
                     "scaffold": scaffold, "heavy_atoms": mol.GetNumHeavyAtoms()})
    rows.sort(key=lambda r: r["smiles"])
    with open(out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_ligands(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        r["pchembl"] = float(r["pchembl"])
    return rows


def split(rows, seed, test=0.2, val=0.1):
    """(train, val, test) lists of rows; whole scaffold groups are assigned at random (acyclic molecules form one group)."""
    groups = {}
    for r in rows:
        groups.setdefault(r["scaffold"], []).append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = len(rows)
    out = {"test": [], "val": [], "train": []}
    for k in keys:
        name = "test" if len(out["test"]) < test * n else "val" if len(out["val"]) < val * n else "train"
        out[name] += groups[k]
    return out["train"], out["val"], out["test"]


def load_decoys(dude_dir, dude_large_dir, n_train_pool=6000, seed=0):
    """(training decoys, held-out test decoys). The test decoys are the 2000 of dude_large; the training pool is drawn from
    the rest of the DUD-E androgen receptor decoy file, so the two never overlap."""
    from evaluation.surrogates.dude import clean
    test = [r["smiles"] for r in csv.DictReader(open(os.path.join(dude_large_dir, "molecules.csv"))) if r["source"] == "decoy"]
    banned = set(test)
    pool = []
    for line in open(os.path.join(dude_large_dir, "andr_decoys_final.ism")):
        if line.strip():
            pool.append(line.split()[0])
    random.Random(seed + 1).shuffle(pool)
    train = []
    for s in pool:
        c = clean(s)
        if c and c not in banned:
            train.append(c)
        if len(train) == n_train_pool:
            break
    return train, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="result/surrogates/finetune")
    parser.add_argument("--target", default="CHEMBL1871")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    raw = download(args.target, os.path.join(args.out, "chembl_ar_raw.json"))
    rows = build(raw, os.path.join(args.out, "ar_ligands.csv"))
    p = [r["pchembl"] for r in rows]
    print(f"{len(rows)} molecules, {len({r['scaffold'] for r in rows})} scaffolds; pChEMBL >= {ACTIVE}: {sum(x >= ACTIVE for x in p)}, "
          f"< {WEAK}: {sum(x < WEAK for x in p)}, in between {sum(WEAK <= x < ACTIVE for x in p)}")
    for seed in (0, 1, 2):
        tr, va, te = split(rows, seed)
        print(f"seed {seed}: train {len(tr)}, val {len(va)}, test {len(te)} (test potent {sum(r['pchembl'] >= ACTIVE for r in te)}, weak {sum(r['pchembl'] < WEAK for r in te)})")
    tr_decoys, te_decoys = load_decoys("result/surrogates/dude", "result/surrogates/dude_large")
    print(f"decoys: {len(tr_decoys)} for training, {len(te_decoys)} held out")
