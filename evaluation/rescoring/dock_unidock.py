"""Dock the benchmark molecules with Uni-Dock (added 2026-12-09): batch GPU docking with the Vina scoring function.

    python -m evaluation.rescoring.dock_unidock --dir result/docking_audit/her2_enrichment/rescoring --out <new dir>
        [--search_mode balance|fast|detail] [--num_modes 9]

`--dir` is the folder of `prepare.py` (`ligands/m<i>.sdf`, `box.json`, `pocket_10.0.pdb`); `--out` is a new folder with the
same layout as a GNINA run, so `score_genscore.py --dir <out>` runs unchanged on it: `docked/m<i>.sdf` (heavy atoms only,
the poses of Uni-Dock written onto the RDKit molecule of the input, SD property `unidock_affinity` in kcal/mol, best first)
and `unidock_times.csv` (ligand preparation, GPU docking of the whole batch, pose conversion: seconds in total and per
molecule). Steps: ligand PDBQT from the SDF with `obabel` (the search's own pipeline uses scrub.py + obabel; here the 3D
molecule of the benchmark is converted as it is), one `unidock` call for ALL ligands (that is what the tool is made for),
conversion of the PDBQT poses. Box = the Vina box of the search (`box.json`), receptor = the PDBQT the search's Vina uses.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import time

from rdkit import Chem
from rdkit.Geometry import Point3D

UNIDOCK = os.path.expanduser("~/.cache/dsmc-benchmark/unidock/unidock")
RECEPTOR = "data/proteins/her2/her2_structures/her2_3pp0.pdbqt"
ELEMENT = {"A": "C", "C": "C", "N": "N", "NA": "N", "OA": "O", "O": "O", "SA": "S", "S": "S", "F": "F", "Cl": "Cl",
           "CL": "Cl", "Br": "Br", "BR": "Br", "P": "P", "I": "I"}


def heavy_atom(line):
    """(element, x, y, z) of an ATOM line of a PDBQT, None for a hydrogen."""
    kind = line[77:79].strip()
    if kind.startswith("H"):
        return None
    return ELEMENT[kind], float(line[30:38]), float(line[38:46]), float(line[46:54])


def read_input_atoms(path):
    """The heavy atoms of a ligand PDBQT in file order (obabel writes the torsion tree: root first, so NOT the SDF order)."""
    atoms = [heavy_atom(l) for l in open(path) if l.startswith(("ATOM", "HETATM"))]
    return [a for a in atoms if a is not None]


def read_poses(path):
    """[(affinity, [heavy atoms in the order of the input PDBQT])] of a multi-model output PDBQT, best pose first."""
    poses, atoms, affinity = [], None, None
    for line in open(path):
        if line.startswith("MODEL"):
            atoms, affinity = [], None
        elif line.startswith("REMARK VINA RESULT"):
            affinity = float(line.split()[3])
        elif line.startswith(("ATOM", "HETATM")) and atoms is not None:
            atom = heavy_atom(line)
            if atom is not None:
                atoms.append(atom)
        elif line.startswith("ENDMDL") and atoms is not None:
            poses.append((affinity, atoms))
            atoms = None
    return poses


def atom_map(template, input_atoms, tolerance=0.01):
    """For every heavy atom of the input PDBQT the index of the atom of the RDKit molecule at the same place (the PDBQT
    holds the coordinates of the SDF, rounded to 0.001); None when some atom has no partner of the same element."""
    xyz = template.GetConformer().GetPositions()
    out = []
    for element, x, y, z in input_atoms:
        d = ((xyz - [x, y, z]) ** 2).sum(axis=1) ** 0.5
        i = int(d.argmin())
        if d[i] > tolerance or template.GetAtomWithIdx(i).GetSymbol() != element:
            return None
        out.append(i)
    return out if len(set(out)) == len(out) == template.GetNumAtoms() else None


def write_sdf(template_path, input_pdbqt, poses, out_path):
    """The poses written onto the heavy-atom RDKit molecule of the input (atoms matched by their input coordinates, because
    the PDBQT order differs from the SDF order); returns the pose count. A pose that does not have the input's atoms
    (element by element) is skipped."""
    template = Chem.RemoveHs(Chem.MolFromMolFile(template_path, removeHs=False, sanitize=True))
    input_atoms = read_input_atoms(input_pdbqt)
    mapping = atom_map(template, input_atoms)
    writer = Chem.SDWriter(out_path)
    written = 0
    for affinity, atoms in poses:
        if mapping is None or [a[0] for a in atoms] != [a[0] for a in input_atoms]:
            continue
        mol = Chem.Mol(template)
        conformer = Chem.Conformer(mol.GetNumAtoms())
        for j, (_, x, y, z) in enumerate(atoms):
            conformer.SetAtomPosition(mapping[j], Point3D(x, y, z))
        mol.RemoveAllConformers()
        mol.AddConformer(conformer)
        mol.SetProp("unidock_affinity", f"{affinity:.3f}")
        writer.write(mol)
        written += 1
    writer.close()
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--search_mode", default="balance", choices=["fast", "balance", "detail"])
    parser.add_argument("--num_modes", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    box = json.load(open(os.path.join(args.dir, "box.json")))
    for sub in ("docked", "pdbqt_in", "pdbqt_out"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    for name in ("ligands", "box.json", "pocket_10.0.pdb", "receptor.pdb"):
        link = os.path.join(args.out, name)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(args.dir, name)), link)
    names = sorted((f[:-4] for f in os.listdir(os.path.join(args.dir, "ligands")) if f.endswith(".sdf")), key=lambda n: int(n[1:]))

    start = time.time()
    for name in names:
        prepared = os.path.join(args.dir, "pdbqt_prepared", name + ".pdbqt")
        if os.path.exists(prepared):  # made by prepare_variants.py (the search's own scrub + obabel pipeline)
            shutil.copy(prepared, os.path.join(args.out, "pdbqt_in", name + ".pdbqt"))
            continue
        subprocess.run(["obabel", "-isdf", os.path.join(args.dir, "ligands", name + ".sdf"), "-opdbqt", "-O",
                        os.path.join(args.out, "pdbqt_in", name + ".pdbqt")], capture_output=True, check=True)
    t_prep = time.time() - start

    index = os.path.join(args.out, "ligand_index.txt")
    with open(index, "w") as handle:
        handle.write("\n".join(os.path.abspath(os.path.join(args.out, "pdbqt_in", n + ".pdbqt")) for n in names) + "\n")
    cmd = [UNIDOCK, "--receptor", RECEPTOR, "--ligand_index", index,
           *sum(([f"--center_{a}", str(c)] for a, c in zip("xyz", box["center"])), []),
           *sum(([f"--size_{a}", str(s)] for a, s in zip("xyz", box["size"])), []),
           "--dir", os.path.join(args.out, "pdbqt_out"), "--search_mode", args.search_mode,
           "--num_modes", str(args.num_modes), "--seed", str(args.seed)]
    start = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    t_dock = time.time() - start
    open(os.path.join(args.out, "unidock.log"), "w").write(result.stdout + result.stderr)
    if result.returncode != 0:
        raise SystemExit(f"unidock failed ({result.returncode}), see unidock.log")

    start = time.time()
    skipped = []
    for name in names:
        poses = read_poses(os.path.join(args.out, "pdbqt_out", name + "_out.pdbqt"))
        if not write_sdf(os.path.join(args.dir, "ligands", name + ".sdf"), os.path.join(args.out, "pdbqt_in", name + ".pdbqt"),
                         poses, os.path.join(args.out, "docked", name + ".sdf")):
            skipped.append(name)
    t_convert = time.time() - start
    n = len(names)
    with open(os.path.join(args.out, "unidock_times.csv"), "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["step", "seconds_total", "seconds_per_molecule", "molecules"])
        for step, seconds in (("ligand preparation (obabel)", t_prep), ("docking (one unidock call, whole batch)", t_dock),
                              ("pose conversion", t_convert)):
            w.writerow([step, f"{seconds:.1f}", f"{seconds / n:.3f}", n])
    print(f"{n} molecules, mode {args.search_mode}: prepare {t_prep:.1f} s, dock {t_dock:.1f} s ({t_dock / n:.2f} s per molecule), "
          f"convert {t_convert:.1f} s; skipped (no pose matched the molecule): {skipped}")


if __name__ == "__main__":
    main()
