"""Inputs for the rescoring benchmark (GNINA, GenScore, PIGNet2) on the HER2 binder / decoy set (added 2026-12-09).

    python -m evaluation.rescoring.prepare --molecules result/docking_audit/her2_enrichment/molecules_80.csv --out result/docking_audit/her2_enrichment/rescoring

Writes in `<out>`: `ligands/m<row>.sdf` (one 3D conformer with hydrogens per molecule, RDKit ETKDG + MMFF, the
SMILES as given, i.e. neutral as in the Vina and Boltz-2 runs), `receptor.pdb` (the 3PP0 chain A that Vina docks into, no
ligand), `ref_ligand.pdb` (the crystal inhibitor 03Q of 3PP0, for the pocket definition), `pocket_10.0.pdb` (residues
with an atom within 10 A of the crystal inhibitor: GenScore's input), `box.json` (the Vina box of the search).
"""

import argparse
import csv
import json
import os

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

PDB3PP0 = os.path.expanduser("~/.cache/dsmc-benchmark/pdb/3PP0.pdb")
RECEPTOR = "data/proteins/her2/her2_structures/her2_3pp0.pdb"
BOX = "data/proteins/her2/her2_box.txt"


def read_box(path=BOX):
    values = {}
    for line in open(path):
        if "=" in line:
            key, value = line.split("=")
            values[key.strip()] = float(value)
    return {"center": [values[f"center_{a}"] for a in "xyz"], "size": [values[f"size_{a}"] for a in "xyz"]}


def embed(smiles, seed=0):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    except Exception:
        pass
    return mol


def pocket(receptor_lines, ligand_xyz, radius):
    residues = {}
    for line in receptor_lines:
        if line.startswith("ATOM"):
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            residues.setdefault(line[17:27], []).append((line, xyz))
    keep = [r for r, atoms in residues.items()
            if min(np.linalg.norm(ligand_xyz - xyz, axis=1).min() for _, xyz in atoms) <= radius]
    return [line for r, atoms in residues.items() if r in keep for line, _ in atoms]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecules", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(os.path.join(args.out, "ligands"), exist_ok=True)
    rows = list(csv.DictReader(open(args.molecules)))
    failed = []
    for i, row in enumerate(rows):
        mol = embed(row["smiles"])
        if mol is None:
            failed.append(i)
            continue
        writer = Chem.SDWriter(os.path.join(args.out, "ligands", f"m{i}.sdf"))
        mol.SetProp("_Name", f"m{i}")
        writer.write(mol)
        writer.close()
    receptor = [l for l in open(RECEPTOR) if l.startswith(("ATOM", "TER"))]
    open(os.path.join(args.out, "receptor.pdb"), "w").writelines(receptor)
    ref = [l for l in open(PDB3PP0) if l.startswith("HETATM") and l[17:20] == "03Q" and l[21] == "A"]
    open(os.path.join(args.out, "ref_ligand.pdb"), "w").writelines(ref)
    xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in ref])
    lines = pocket(receptor, xyz, 10.0)
    open(os.path.join(args.out, "pocket_10.0.pdb"), "w").writelines(lines + ["END\n"])
    json.dump(read_box(), open(os.path.join(args.out, "box.json"), "w"))
    print(f"{len(rows) - len(failed)} ligands written, {len(failed)} failed to embed {failed}; crystal ligand {len(ref)} atoms; "
          f"pocket {len({l[17:27] for l in lines})} residues")


if __name__ == "__main__":
    main()
