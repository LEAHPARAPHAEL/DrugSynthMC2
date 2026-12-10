"""Ligand preparation variants for the HER2 benchmark (added 2026-12-10): is the RDKit preparation of the benchmark enough?

    python -m evaluation.rescoring.prepare_variants --base result/docking_audit/her2_enrichment/rescoring \
        --molecules result/docking_audit/her2_enrichment/molecules_80.csv --out <folder> --variant scrub|scrub_flat|rdkit_seed<N>|rdkit_flat

Writes a folder laid out like `prepare.py`'s (symlinks to `box.json`, `receptor.pdb`, `pocket_10.0.pdb`, `ref_ligand.pdb` of
`--base`) with `ligands/m<row>.sdf` made by the chosen variant, so `dock_unidock.py --dir <folder>` and `score_genscore.py`
run on it unchanged. Variants:
  scrub        the SEARCH's own pipeline (`scoring.vina.prepare_ligand`: scrub.py at pH 7 + obabel -h --partialcharge eem),
               SMILES as in the benchmark (stereo kept); also writes `pdbqt_prepared/m<row>.pdbqt`, which `dock_unidock.py`
               uses instead of converting the SDF itself;
  scrub_flat   the same with the stereo centres removed from the SMILES (the search's molecules have none);
  rdkit_seed<N> the benchmark's RDKit preparation (ETKDG + MMFF, neutral) with conformer seed N (the benchmark used 0; seed 1 gives the SAME
               conformers as seed 0, checked on all 80 molecules, so use N >= 2 for other ones);
  rdkit_flat   RDKit preparation (seed 0) of the SMILES without stereo.
`changes.csv` lists for every molecule the heavy-atom count, the formal charge of the prepared molecule and whether it
differs from the neutral input (protonation / deprotonation by scrub).
"""

import argparse
import csv
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor

from rdkit import Chem

from evaluation.rescoring.prepare import embed


def flat(smiles):
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def prepare_scrub(task):
    from scoring.vina import prepare_ligand

    i, smiles, out = task
    sdf = os.path.join(out, "ligands", f"m{i}.sdf")
    pdbqt = os.path.join(out, "pdbqt_prepared", f"m{i}.pdbqt")
    try:
        prepare_ligand("her2", smiles, pdbqt, sdf)
    except Exception as error:  # the search would count this as a failed score
        return i, f"failed: {type(error).__name__}"
    return i, "ok"


def prepare_rdkit(task):
    i, smiles, out, seed = task
    mol = embed(smiles, seed=seed)
    if mol is None:
        return i, "failed: embedding"
    mol.SetProp("_Name", f"m{i}")
    writer = Chem.SDWriter(os.path.join(out, "ligands", f"m{i}.sdf"))
    writer.write(mol)
    writer.close()
    return i, "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--molecules", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", required=True,
                        help="scrub, scrub_flat, rdkit_flat or rdkit_seed<N> (the benchmark recipe with conformer seed N)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for sub in ("ligands", "pdbqt_prepared"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    for name in ("box.json", "receptor.pdb", "pocket_10.0.pdb", "ref_ligand.pdb"):
        link = os.path.join(args.out, name)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(args.base, name)), link)
    rows = list(csv.DictReader(open(args.molecules)))
    smiles = [flat(r["smiles"]) if args.variant.endswith("flat") else r["smiles"] for r in rows]
    out = os.path.abspath(args.out)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.variant.startswith("scrub"):
            results = list(pool.map(prepare_scrub, [(i, s, out) for i, s in enumerate(smiles)]))
        else:
            seed = int(args.variant[len("rdkit_seed"):]) if args.variant.startswith("rdkit_seed") else 0
            results = list(pool.map(prepare_rdkit, [(i, s, out, seed) for i, s in enumerate(smiles)]))
    failed = [i for i, status in results if status != "ok"]
    with open(os.path.join(args.out, "changes.csv"), "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["row", "status", "heavy_atoms", "formal_charge", "input_charge", "heavy_atoms_input", "changed"])
        n_changed = 0
        for i, status in results:
            if status != "ok":
                w.writerow([i, status, "", "", "", "", ""])
                continue
            mol = Chem.MolFromMolFile(os.path.join(args.out, "ligands", f"m{i}.sdf"), removeHs=False)
            source = Chem.MolFromSmiles(smiles[i])
            charge, charge_in = Chem.GetFormalCharge(mol), Chem.GetFormalCharge(source)
            heavy = sum(a.GetAtomicNum() > 1 for a in mol.GetAtoms())
            neutral_hydrogens = sum(a.GetTotalNumHs() for a in source.GetAtoms())
            hydrogens = sum(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
            changed = int(charge != charge_in or hydrogens != neutral_hydrogens or heavy != source.GetNumHeavyAtoms())
            n_changed += changed
            w.writerow([i, status, heavy, charge, charge_in, source.GetNumHeavyAtoms(), changed])
    print(f"{args.variant}: {len(rows) - len(failed)} prepared, {len(failed)} failed {failed}; "
          f"{n_changed} differ from the neutral input (charge, hydrogens or heavy atoms)")


if __name__ == "__main__":
    main()
