"""Is the receptor file the problem? Dock the crystal steroids into holo receptors prepared from the PDB entries.

    python -m evaluation.docking_audit.receptors [--out result/docking_audit]

The crystal ligands are docked (CPU Vina, exhaustiveness 32, 15 A box centred on the crystal ligand, three seeds) into
  shipped       `ar_ap.pdbqt`, the receptor the search docks
  ar_ap re-prep `ar_ap.pdb` converted to PDBQT here (obabel), same coordinates: separates the file format from the geometry
  1E3G / 2AM9 / 1T65   the holo entries (chain A, ligand and waters removed), converted the same way, in their own frames
Cross-docking is included (every steroid into every holo receptor), because a pocket shaped by one steroid also has to hold
the others. Pose RMSD is measured against the crystal ligand of the SAME entry the ligand comes from, carried into the
frame of the receptor it is docked into.
"""

import argparse
import csv
import logging
import os
import subprocess

import numpy as np

from evaluation.docking_audit import redock as R
from evaluation.docking_audit import structures as S
from scoring import vina as V
from settings.config import Config, activate

logger = logging.getLogger(__name__)
HOLO = {"1E3G": "R18", "2AM9": "TES", "1T65": "DHT"}


def write_protein_pdb(path_in: str, path_out: str):
    """Chain A ATOM records only (no ligand, water, ions, alternate locations other than A)."""
    with open(path_in) as f, open(path_out, "w") as out:
        for line in f:
            if line.startswith("ATOM") and line[21] == "A" and line[16] in " A":
                out.write(line)
        out.write("END\n")


def to_pdbqt(pdb: str, pdbqt: str):
    """Rigid receptor PDBQT with hydrogens added and AutoDock atom types (OpenBabel)."""
    subprocess.run(["obabel", pdb, "-O", pdbqt, "-xr", "-h"], check=True, capture_output=True)


def run(out_dir: str, seeds: int, exhaustiveness: int, cpu: int) -> list:
    R.add_helpers_to_path()
    activate(Config())
    work = os.path.join(out_dir, "work", "receptors")
    os.makedirs(work, exist_ok=True)
    shipped_pdbqt = V.receptor_path("ar")
    ap_pdb = os.path.splitext(shipped_pdbqt)[0] + ".pdb"
    ap_atoms = S.read_atoms(ap_pdb)
    receptors = {"shipped": (shipped_pdbqt, ap_atoms)}
    write_protein_pdb(ap_pdb, os.path.join(work, "ar_ap.pdb"))
    to_pdbqt(os.path.join(work, "ar_ap.pdb"), os.path.join(work, "ar_ap.pdbqt"))
    receptors["ar_ap re-prep"] = (os.path.join(work, "ar_ap.pdbqt"), ap_atoms)
    for code in HOLO:
        write_protein_pdb(S.fetch(code), os.path.join(work, f"{code}.pdb"))
        to_pdbqt(os.path.join(work, f"{code}.pdb"), os.path.join(work, f"{code}.pdbqt"))
        receptors[code] = (os.path.join(work, f"{code}.pdbqt"), S.read_atoms(os.path.join(work, f"{code}.pdb")))
    ligands = [x for x in R.LIGANDS if x[1] in HOLO]
    rows = []
    for ligand_name, code, resname, template in ligands:
        ligand = None
        for receptor_name, (pdbqt, atoms) in receptors.items():
            crystal, smiles, _ = S.crystal_ligand(code, resname, template, atoms)    # in this receptor's frame
            if ligand is None:
                ligand = R.prepare(smiles, os.path.join(work))
                os.replace(ligand, os.path.join(work, f"lig_{code}.pdbqt"))
                ligand = os.path.join(work, f"lig_{code}.pdbqt")
            centre = crystal.GetConformer().GetPositions().mean(0)
            for seed in range(seeds):
                out = os.path.join(work, f"out_{code}_{receptor_name.replace(' ', '_')}_{seed}.pdbqt")
                R.dock(pdbqt, ligand, centre, 15.0, exhaustiveness, seed + 1, cpu, out)
                scores = R.affinities(out)
                rmsds = [R.symmetric_rmsd(p, crystal) for p in R.poses(out, work)]
                rows.append({"ligand": ligand_name, "receptor": receptor_name, "seed": seed + 1, "affinity": scores[0],
                             "rmsd_best_mode": rmsds[0], "rmsd_closest_mode": float(np.nanmin(rmsds))})
                logger.info("%s into %s: %.2f kcal/mol, RMSD %.2f (closest %.2f)", ligand_name, receptor_name, scores[0], rmsds[0], np.nanmin(rmsds))
    with open(os.path.join(out_dir, "receptors.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summary(rows: list) -> str:
    lines = ["| ligand | receptor | affinity (kcal/mol) | best-mode RMSD (A) | closest-mode RMSD (A) |", "|---|---|---|---|---|"]
    for key in dict.fromkeys((r["ligand"], r["receptor"]) for r in rows):
        sel = [r for r in rows if (r["ligand"], r["receptor"]) == key]
        lines.append(f"| {key[0]} | {key[1]} | {np.mean([r['affinity'] for r in sel]):.2f} | "
                     f"{np.mean([r['rmsd_best_mode'] for r in sel]):.2f} | {np.mean([r['rmsd_closest_mode'] for r in sel]):.2f} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="result/docking_audit")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--cpu", type=int, default=12)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rows = run(args.out, args.seeds, args.exhaustiveness, args.cpu)
    table = summary(rows)
    with open(os.path.join(args.out, "receptors.md"), "w") as f:
        f.write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
