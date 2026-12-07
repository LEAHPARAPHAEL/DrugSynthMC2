"""Does a prepared receptor hold its own crystal ligand? (redocking check for `preprocessing.prepare_receptors`)

    python -m evaluation.docking_audit.validate_receptors --json <proteins_dir>/<p>/<p>_structures/<receptor>.json ... \
        [--seeds 3] [--exhaustiveness 32] [--cpu 12] [--out result/docking_audit/receptors_new]

For every provenance file written by `preprocessing.prepare_receptors` the ligand of the same PDB entry and chain is
rebuilt from the RCSB chemical component (bond orders; stereochemistry from the crystal coordinates), re-prepared with
the search's own ligand preparation (`scoring.vina.prepare_ligand`) and docked with CPU Vina into the box of the
provenance file. The receptor is the entry itself, so the crystal pose needs no superposition. Success = the best mode
within 2 A (symmetry-aware heavy-atom RMSD) of the crystal pose; also reported: the closest of the nine modes and the
affinity. Needs `vina`, `scrub.py`, `obabel` (see `redock.add_helpers_to_path`) and network access for the component SMILES.
"""

import argparse
import csv
import json
import logging
import os
import subprocess
import time
import urllib.request

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from evaluation.docking_audit import redock as R
from preprocessing.prepare_receptors import fetch, ligand_coordinates
from settings.config import Config, activate

logger = logging.getLogger(__name__)


def component_smiles(resname: str) -> str:
    """Stereo-free SMILES of a PDB chemical component (RCSB data API)."""
    with urllib.request.urlopen(f"https://data.rcsb.org/rest/v1/core/chemcomp/{resname}", timeout=60) as response:
        data = json.load(response)
    descriptors = data["rcsb_chem_comp_descriptor"]
    smiles = descriptors.get("SMILES") or descriptors["SMILES_stereo"]
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)


def crystal_ligand(pdb: str, chain: str, resname: str):
    """(RDKit molecule with the crystal coordinates and bond orders, isomeric SMILES) of the ligand of an entry."""
    lines = open(fetch(pdb), errors="replace").read().splitlines()
    ligand_coordinates(lines, chain, resname)                       # raises when absent
    rows = []
    for line in lines:
        if line.startswith("HETATM") and line[21] == chain and line[17:20].strip() == resname and line[16] in " A":
            element = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if element not in ("H", "D"):
                rows.append(f"HETATM{len(rows) + 1:5d} {line[12:16]} {resname:>3s} A   1    {line[30:54]}  1.00  0.00          {element:>2s}")
    mol = Chem.MolFromPDBBlock("\n".join(rows) + "\nEND\n", sanitize=False, removeHs=False, proximityBonding=True)
    mol = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(component_smiles(resname)), mol)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol, Chem.MolToSmiles(Chem.RemoveHs(mol))


def dock_box(receptor, ligand, box, exhaustiveness, seed, cpu, out) -> float:
    c, s = box["center"], box["size"]
    command = ["vina", "--receptor", receptor, "--ligand", ligand, "--out", out,
               "--center_x", f"{c[0]}", "--center_y", f"{c[1]}", "--center_z", f"{c[2]}",
               "--size_x", f"{s[0]}", "--size_y", f"{s[1]}", "--size_z", f"{s[2]}",
               "--exhaustiveness", str(exhaustiveness), "--num_modes", "9", "--seed", str(seed), "--cpu", str(cpu)]
    started = time.time()
    subprocess.run(command, check=True, capture_output=True, text=True)
    return time.time() - started


def validate(provenance_path: str, seeds: int, exhaustiveness: int, cpu: int, work: str) -> list:
    provenance = json.load(open(provenance_path))
    receptor = provenance_path[:-5] + ".pdbqt"
    crystal, smiles = crystal_ligand(provenance["pdb"], provenance["chain"], provenance["ligand_for_box"])
    stem = os.path.join(work, f"{provenance['protein']}_{provenance['pdb']}")
    os.makedirs(stem, exist_ok=True)
    ligand = R.prepare(smiles, stem)
    rows = []
    for seed in range(1, seeds + 1):
        out = os.path.join(stem, f"out_{seed}.pdbqt")
        seconds = dock_box(receptor, ligand, provenance["box"], exhaustiveness, seed, cpu, out)
        scores = R.affinities(out)
        rmsds = [R.symmetric_rmsd(p, crystal) for p in R.poses(out, stem)]
        rows.append({"protein": provenance["protein"], "pdb": provenance["pdb"], "ligand": provenance["ligand_for_box"],
                     "heavy_atoms": crystal.GetNumHeavyAtoms(), "seed": seed, "affinity": scores[0],
                     "rmsd_best_mode": rmsds[0], "rmsd_closest_mode": float(np.nanmin(rmsds)), "seconds": round(seconds)})
        logger.info("%s %s %s: %.2f kcal/mol, best mode %.2f A, closest %.2f A (%d s)", provenance["protein"], provenance["pdb"],
                    provenance["ligand_for_box"], scores[0], rmsds[0], np.nanmin(rmsds), seconds)
    return rows


def summary(rows: list) -> str:
    lines = ["| protein | entry | ligand | atoms | affinity (kcal/mol) | best mode RMSD (A) | closest mode (A) | success runs |", "|---|---|---|---|---|---|---|---|"]
    for key in dict.fromkeys((r["protein"], r["pdb"], r["ligand"]) for r in rows):
        group = [r for r in rows if (r["protein"], r["pdb"], r["ligand"]) == key]
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {group[0]['heavy_atoms']} | {np.mean([r['affinity'] for r in group]):.2f} | "
                     f"{np.mean([r['rmsd_best_mode'] for r in group]):.2f} | {np.mean([r['rmsd_closest_mode'] for r in group]):.2f} | "
                     f"{sum(r['rmsd_best_mode'] < R.SUCCESS_RMSD for r in group)} / {len(group)} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", nargs="+", required=True, help="provenance files of prepare_receptors")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--cpu", type=int, default=os.cpu_count())
    parser.add_argument("--out", default="result/docking_audit/receptors_new")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    R.add_helpers_to_path()
    activate(Config())
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for path in args.json:
        rows += validate(path, args.seeds, args.exhaustiveness, args.cpu, os.path.join(args.out, "work"))
    with open(os.path.join(args.out, "redock.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = summary(rows)
    with open(os.path.join(args.out, "redock.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
