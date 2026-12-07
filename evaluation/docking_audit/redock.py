"""Redocking: does the docking setup of the search put known ligands where the crystal structures have them?

    python -m evaluation.docking_audit.redock [--out result/docking_audit] [--seeds 3] [--cpu 12]

Crystal ligands of androgen-receptor structures (PDB: R1881 1E3G, testosterone 2AM9, dihydrotestosterone 1T65, and
bicalutamide in the W741L mutant 1Z95, which a wild-type pocket cannot hold: a negative control) are carried into the
frame of the receptor the search docks (`vina.receptor_files["ar"]`), re-prepared from their own SMILES with the search's
ligand preparation (`scoring.vina.prepare_ligand`: scrub.py + obabel), and docked with CPU Vina into three boxes: the box
file of the search, a 15 A box centred on the crystal ligand, and a 22 A box centred on it. Reported per run: the affinity
of the best mode, the symmetry-aware heavy-atom RMSD of the best mode and of the closest of the nine modes to the crystal
pose (success = under 2 A), and the distance of the box centre to the crystal ligand. `vina`, `scrub.py` and `obabel` must
be on PATH (the helper environments of evaluation/surrogates are added when they exist).
"""

import argparse
import csv
import logging
import os
import re
import subprocess
import time

import numpy as np
from rdkit import Chem

from evaluation.docking_audit import structures as S
from settings.config import Config, activate
from scoring import vina as V

logger = logging.getLogger(__name__)

HELPERS = os.path.expanduser("~/.cache/dsmc-benchmark")
LIGANDS = [   # (name, PDB code, residue name, stereo-free template SMILES)
    ("R1881 (metribolone)", "1E3G", "R18", "CC12C=CC3=C4CCC(=O)C=C4CCC3C1CCC2(C)O"),
    ("testosterone", "2AM9", "TES", "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O"),
    ("dihydrotestosterone", "1T65", "DHT", "CC12CCC3C(CCC4CC(=O)CCC34C)C1CCC2O"),
    ("bicalutamide in W741L (control)", "1Z95", "198", "CC(O)(CS(=O)(=O)c1ccc(F)cc1)C(=O)Nc1ccc(C#N)c(C(F)(F)F)c1"),
]
SUCCESS_RMSD = 2.0


def add_helpers_to_path():
    for folder in (os.path.join(HELPERS, "env-dock", "bin"), os.path.join(HELPERS, "bin")):
        if os.path.isdir(folder) and folder not in os.environ["PATH"].split(os.pathsep):
            os.environ["PATH"] = folder + os.pathsep + os.environ["PATH"]


def read_box(path: str) -> dict:
    """center_x/y/z, size_x/y/z, exhaustiveness of a Vina box file."""
    values = {}
    for line in open(path):
        m = re.match(r"\s*(\w+)\s*=\s*([-\d.eE+]+)", line)
        if m:
            values[m.group(1)] = float(m.group(2))
    return values


def generic_graph(mol):
    """Heavy-atom graph with element labels only (single bonds, no charges, no aromaticity): bond orders differ between
    the template mol and an obabel reading of a PDBQT pose, the connectivity does not."""
    rw = Chem.RWMol(mol)
    for idx in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1), reverse=True):
        rw.RemoveAtom(idx)
    for atom in rw.GetAtoms():
        atom.SetIsAromatic(False)
        atom.SetFormalCharge(0)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
    for bond in rw.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def symmetric_rmsd(pose, crystal) -> float:
    """Heavy-atom RMSD between a pose and the crystal ligand over all graph automorphisms (no superposition)."""
    pose_g, crystal_g = generic_graph(pose), generic_graph(crystal)
    matches = pose_g.GetSubstructMatches(crystal_g, uniquify=False, maxMatches=20000, useChirality=False)
    if not matches:
        return float("nan")
    p = pose_g.GetConformer().GetPositions()
    c = crystal_g.GetConformer().GetPositions()
    return float(min(np.sqrt(np.mean(np.sum((p[list(m)] - c) ** 2, axis=1))) for m in matches))


def affinities(pdbqt: str) -> list:
    return [float(m.group(1)) for m in re.finditer(r"REMARK VINA RESULT:\s+(-?[\d.]+)", open(pdbqt).read())]


def poses(pdbqt: str, directory: str) -> list:
    """The modes of a Vina output as RDKit molecules (obabel perceives bonds from the coordinates)."""
    sdf = os.path.join(directory, "poses.sdf")
    subprocess.run(["obabel", pdbqt, "-O", sdf], check=True, capture_output=True)
    return [m for m in Chem.SDMolSupplier(sdf, sanitize=False, removeHs=False) if m is not None]


def dock(receptor, ligand_pdbqt, center, size, exhaustiveness, seed, cpu, out, modes=9) -> float:
    command = ["vina", "--receptor", receptor, "--ligand", ligand_pdbqt, "--out", out,
               "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}", "--center_z", f"{center[2]:.3f}",
               "--size_x", f"{size}", "--size_y", f"{size}", "--size_z", f"{size}",
               "--exhaustiveness", str(exhaustiveness), "--num_modes", str(modes), "--seed", str(seed), "--cpu", str(cpu)]
    started = time.time()
    subprocess.run(command, check=True, capture_output=True, text=True)
    return time.time() - started


def prepare(smiles: str, directory: str) -> str:
    pdbqt, sdf = os.path.join(directory, "lig.pdbqt"), os.path.join(directory, "lig.sdf")
    V.prepare_ligand("ar", smiles, pdbqt, sdf)
    return pdbqt


def run(out_dir: str, seeds: int, exhaustiveness: int, cpu: int) -> list:
    add_helpers_to_path()
    config = Config()
    activate(config)
    receptor_pdbqt = V.receptor_path("ar")
    receptor_pdb = os.path.splitext(receptor_pdbqt)[0] + ".pdb"
    receptor_atoms = S.read_atoms(receptor_pdb)
    shipped = read_box(os.path.join(config.paths.proteins_dir, "ar", "ar_box.txt"))
    shipped_center = np.array([shipped["center_x"], shipped["center_y"], shipped["center_z"]])
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for name, code, resname, template in LIGANDS:
        crystal, smiles, fit = S.crystal_ligand(code, resname, template, receptor_atoms)
        centroid = crystal.GetConformer().GetPositions().mean(0)
        boxes = {"search box (15 A, as shipped)": (shipped_center, shipped["size_x"]),
                 "15 A centred on ligand": (centroid, 15.0), "22 A centred on ligand": (centroid, 22.0)}
        work = os.path.join(out_dir, "work", code)
        os.makedirs(work, exist_ok=True)
        ligand = prepare(smiles, work)
        for box_name, (center, size) in boxes.items():
            for seed in range(seeds):
                out = os.path.join(work, f"out_{abs(hash(box_name)) % 10**6}_{seed}.pdbqt")
                seconds = dock(receptor_pdbqt, ligand, center, size, exhaustiveness, seed + 1, cpu, out)
                scores = affinities(out)
                rmsds = [symmetric_rmsd(p, crystal) for p in poses(out, work)]
                rows.append({"ligand": name, "pdb": code, "box": box_name, "seed": seed + 1,
                             "box_centre_to_ligand": float(np.linalg.norm(center - centroid)), "affinity": scores[0],
                             "rmsd_best_mode": rmsds[0], "rmsd_closest_mode": float(np.nanmin(rmsds)),
                             "closest_mode": int(np.nanargmin(rmsds)) + 1, "modes": len(scores), "seconds": round(seconds, 1)})
                logger.info("%s | %s | seed %d: %.2f kcal/mol, RMSD %.2f (closest of %d modes %.2f) in %.0f s", name, box_name,
                            seed + 1, scores[0], rmsds[0], len(rmsds), np.nanmin(rmsds), seconds)
    with open(os.path.join(out_dir, "redock.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summary(rows: list) -> str:
    lines = ["| ligand | box | box centre to ligand (A) | affinity (kcal/mol) | best-mode RMSD (A) | closest-mode RMSD (A) | success (best mode < 2 A) |",
             "|---|---|---|---|---|---|---|"]
    keys = list(dict.fromkeys((r["ligand"], r["box"]) for r in rows))
    for ligand, box in keys:
        sel = [r for r in rows if r["ligand"] == ligand and r["box"] == box]
        mean = lambda k: float(np.mean([r[k] for r in sel]))
        wins = sum(r["rmsd_best_mode"] < SUCCESS_RMSD for r in sel)
        lines.append(f"| {ligand} | {box} | {sel[0]['box_centre_to_ligand']:.1f} | {mean('affinity'):.2f} | "
                     f"{mean('rmsd_best_mode'):.2f} | {mean('rmsd_closest_mode'):.2f} | {wins}/{len(sel)} |")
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
    with open(os.path.join(args.out, "redock.md"), "w") as f:
        f.write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
