"""Docking receptors from PDB entries: one reproducible recipe per protein (added 2026-12-07).

    python -m preprocessing.prepare_receptors [--protein ar esr1 her2 | ar_t877a ... | --all] [--proteins-dir data/proteins]

For every protein of `TARGETS` this takes the chosen PDB entry, keeps one chain of protein atoms (no ligand, water, ions,
second alternate locations, hydrogens), converts it to a rigid PDBQT receptor (OpenBabel: hydrogens added, AutoDock atom
types, Gasteiger-like partial charges) and writes a Vina box around the crystal ligand of the same chain. Outputs, in
`<proteins_dir>/<protein>/`:

    <protein>_structures/<receptor>.pdb      the cleaned chain (what was converted)
    <protein>_structures/<receptor>.pdbqt    the receptor Vina docks (`vina.receptor_files`)
    <protein>_structures/<receptor>.json     provenance: entry, chain, ligand, residue range, box, date, tool versions
    <protein>_box.txt                        the box (the file the search loads; a previous box is kept once as
                                             `<protein>_box_<legacy>.txt`)

The receptor geometry is the experimental one; nothing is minimised or re-modelled, so a crystallographic gap stays a gap
(reported in the provenance). The box is the bounding box of the crystal ligand plus `BOX_MARGIN` on every side, at least
`BOX_MINIMUM` Angstrom per axis, so a ligand larger than the crystal one still fits; the Vina exhaustiveness is 32 as before.
Needs `obabel` on PATH. Entries are downloaded from RCSB once into `data/targets/` (text files, never executed).
"""

import argparse
import dataclasses
import datetime
import json
import logging
import math
import os
import shutil
import subprocess
import urllib.request

logger = logging.getLogger(__name__)

BOX_MARGIN = 5.0
BOX_MINIMUM = 15.0
EXHAUSTIVENESS = 32
POCKET_CUTOFF = 10.0      # GenScore's own pocket definition: residues with an atom within this distance of the crystal ligand
TARGETS_DIR = "data/targets"


@dataclasses.dataclass(frozen=True)
class Target:
    pdb: str                  # PDB entry
    chain: str                # chain that holds the protein of interest AND its ligand
    ligand: str               # residue name of the crystal ligand that defines the box
    receptor: str             # receptor file stem (the .pdbqt is named in `vina.receptor_files`)
    legacy: str               # stem of the receptor it replaces, for the box backup name
    note: str = ""


# Choices (2026-12-07). The three base proteins are wild-type protein with the natural ligand class bound (agonist state):
#   ar    2AM9, human AR ligand-binding domain + testosterone, 1.64 A; also the receptor of the DUD-E benchmark.
#   esr1  2YJA, human ER alpha ligand-binding domain + estradiol, 1.82 A (chain B; chain A is a stapled peptide).
#   her2  3PP0, human HER2 kinase domain + a reversible ATP-site inhibitor (TAK-285 analogue), 2.25 A, chain A. 7PCD (1.77 A,
#         covalent inhibitor) redocks worse (1.86 A against 0.71 A).
# Variants (also 2026-12-07; each is its own protein folder, used with `protein: <name>`): the resistance mutants of AR and ESR1,
# the antagonist state of ER, the exon-20 insertion of HER2. Every variant is the best-resolved wild-type-numbered crystal with a
# ligand in the pocket that was downloaded to `data/targets/`; the pocket of each is shaped by ITS ligand (a W741L pocket by
# bicalutamide, an antagonist ER pocket by a SERM), so a ligand much unlike the crystal one may dock worse there.
TARGETS = {
    "ar": Target("2AM9", "A", "TES", "ar_2am9", "ar_ap", "wild type, testosterone, 1.64 A"),
    "esr1": Target("2YJA", "B", "EST", "esr1_2yja", "esr1_none", "wild type, estradiol, 1.82 A"),
    "her2": Target("3PP0", "A", "03Q", "her2_3pp0", "her2_kd", "kinase domain + reversible inhibitor, 2.25 A; three engineered surface mutations (M706A, Q711L, M712L, 7 A or more from the ligand)"),
    # --- AR (prostate cancer)
    "ar_t877a": Target("2AX6", "A", "HFT", "ar_2ax6", "previous", "T877A (LNCaP cells), hydroxyflutamide (an antiandrogen that acts as agonist here), 1.5 A"),
    "ar_w741l": Target("1Z95", "A", "198", "ar_1z95", "previous", "W741L, R-bicalutamide: the antagonist-type pocket (helix 12 not sealed on the ligand), 1.8 A"),
    "ar_h874y": Target("2Q7K", "A", "TES", "ar_2q7k", "previous", "H874Y, testosterone, 1.8 A (the coactivator peptide in chain B is left out)"),
    "ar_f876l_t877a": Target("8FH1", "A", "DHT", "ar_8fh1", "previous", "F876L + T877A (enzalutamide resistance), DHT, 1.69 A; this entry numbers the residues +1 (F877L / T878A)"),
    "ar_l702h_h874y": Target("8FH2", "A", "DHT", "ar_8fh2", "previous", "L702H + H874Y, DHT, 1.59 A; this entry numbers the residues +1 (L702H / H875Y)"),
    "ar_l702h_h874y_f876l_t877a": Target("8FGY", "A", "DHT", "ar_8fgy", "previous", "L702H + H874Y + F876L + T877A, DHT, 2.2 A; this entry numbers the residues +1"),
    # --- ER alpha (breast cancer)
    "esr1_antagonist": Target("3ERT", "A", "OHT", "esr1_3ert", "previous", "wild type, 4-hydroxytamoxifen (antagonist state: helix 12 displaced), 1.9 A"),
    "esr1_y537s": Target("5DXE", "A", "EST", "esr1_5dxe", "previous", "Y537S (constitutively active), estradiol, 1.5 A; three S-methylthio-cysteines were turned back into cysteines"),
    "esr1_y537s_antagonist": Target("7UJC", "A", "RAL", "esr1_7ujc", "previous", "Y537S, raloxifene (a SERM bound to the mutant), 1.78 A"),
    # --- HER2 (breast cancer)
    "her2_yvma": Target("8U8X", "A", "W9N", "her2_8u8x", "previous", "kinase domain, the exon-20 YVMA insertion (the common HER2 insertion mutant), 1.69 A"),
    # --- control proteins of the protein-swap test of the docking scorers (2026-12-17, `evaluation/docking_audit/protein_swap.py`): never a target of a campaign
    "egfr": Target("1M17", "A", "AQ4", "egfr_1m17", "previous", "EGFR kinase domain + erlotinib, 2.6 A: the closest relative of HER2 here (a positive control)"),
    "cdk6": Target("5L2S", "A", "6ZV", "cdk6_5l2s", "previous", "CDK6 + abemaciclib, 2.27 A: an unrelated kinase, ATP site"),
    "akt1": Target("4GV1", "A", "0XZ", "akt1_4gv1", "previous", "AKT1 + capivasertib, 1.49 A: another unrelated kinase, ATP site"),
    "parp1": Target("7KK4", "A", "09L", "parp1_7kk4", "previous", "PARP1 catalytic domain + olaparib, 1.96 A: a non-kinase enzyme"),
}
BASE_PROTEINS = ("ar", "esr1", "her2")    # prepared when no --protein is given (the defaults of the search)


def fetch(pdb: str, directory: str = TARGETS_DIR) -> str:
    """Path of the PDB text file of an entry, downloaded from RCSB once (into `directory/<pdb>.pdb`)."""
    candidates = [os.path.join(directory, f"{pdb}.pdb")]
    if os.path.isdir(directory):    # the curated downloads sit in one folder per gene
        candidates += [os.path.join(directory, sub, f"{pdb}.pdb") for sub in sorted(os.listdir(directory))]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{pdb}.pdb")
    with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb}.pdb", timeout=60) as response:
        data = response.read()
    with open(path, "wb") as f:
        f.write(data)
    return path


def _keep_location(line: str) -> bool:
    return line[16] in " A"


# Modified residues written as HETATM inside the chain: parent residue, the parent's atoms (anything else, e.g. the methylthio
# adduct of S-methylthio-cysteine, is dropped) and atom renames. Without this a modified residue would be a hole in the chain.
MODIFIED_RESIDUES = {
    "MSE": ("MET", {"N", "CA", "C", "O", "CB", "CG", "SD", "CE"}, {"SE": "SD"}),
    "SCH": ("CYS", {"N", "CA", "C", "O", "CB", "SG"}, {}),
}


def protein_lines(lines, chain: str) -> list:
    """ATOM records of one chain: first alternate location, no hydrogens. Modified residues (`MODIFIED_RESIDUES`) become their parent."""
    out = []
    for line in lines:
        modified = line.startswith("HETATM") and line[17:20].strip() in MODIFIED_RESIDUES
        if line.startswith("ATOM") or modified:
            if line[21] != chain or not _keep_location(line):
                continue
            element = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if element in ("H", "D"):
                continue
            if modified:
                parent, atoms, renames = MODIFIED_RESIDUES[line[17:20].strip()]
                name = renames.get(line[12:16].strip(), line[12:16].strip())
                if name not in atoms:
                    continue
                element = "S" if name in ("SD", "SG") else element
                line = "ATOM  " + line[6:12] + f" {name:<3s}" + " " + parent + line[20:76] + f"{element:>2s}" + line[78:]
            out.append(line[:16] + " " + line[17:])
    return out


def ligand_coordinates(lines, chain: str, resname: str) -> list:
    """Heavy-atom coordinates (x, y, z) of the ligand `resname` in `chain` (first alternate location)."""
    xyz = []
    for line in lines:
        if line.startswith("HETATM") and line[21] == chain and line[17:20].strip() == resname and _keep_location(line):
            element = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if element not in ("H", "D"):
                xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not xyz:
        raise ValueError(f"no heavy atoms of ligand {resname} in chain {chain}")
    return xyz


def box_from_ligand(xyz, margin: float = BOX_MARGIN, minimum: float = BOX_MINIMUM) -> dict:
    """Centre = middle of the ligand's bounding box; size per axis = extent + 2 margin, at least `minimum`, rounded up to 0.5."""
    axes = list(zip(*xyz))
    centre = [(min(a) + max(a)) / 2 for a in axes]
    size = [max(minimum, math.ceil((max(a) - min(a) + 2 * margin) * 2) / 2) for a in axes]
    return {"center": [round(c, 3) for c in centre], "size": size, "exhaustiveness": EXHAUSTIVENESS}


def box_text(box: dict) -> str:
    c, s = box["center"], box["size"]
    return (f"center_x = {c[0]}\ncenter_y = {c[1]}\ncenter_z = {c[2]}\n\n"
            f"size_x = {s[0]:g}\nsize_y = {s[1]:g}\nsize_z = {s[2]:g}\n\nexhaustiveness = {box['exhaustiveness']}\n")


def pocket_lines(protein_part, ligand_xyz, cutoff: float = POCKET_CUTOFF) -> list:
    """The ATOM lines of every residue with an atom within `cutoff` Angstrom of a ligand atom (the GenScore pocket file)."""
    import numpy as np

    ligand = np.array(ligand_xyz, dtype=float)
    residues = {}
    for line in protein_part:
        if line.startswith("ATOM"):
            residues.setdefault(line[17:27], []).append(line)
    keep = []
    for atoms in residues.values():
        xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in atoms])
        if np.linalg.norm(xyz[:, None, :] - ligand[None, :, :], axis=2).min() <= cutoff:
            keep.extend(atoms)
    return keep


def residue_gaps(lines) -> list:
    """Chain breaks in the cleaned chain: (last residue before, first residue after) wherever the numbering skips."""
    numbers = []
    for line in lines:
        if line[12:16].strip() == "CA":
            numbers.append(int(line[22:26]))
    return [(a, b) for a, b in zip(numbers, numbers[1:]) if b != a + 1]


def obabel_version() -> str:
    try:
        return subprocess.run(["obabel", "-V"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def to_pdbqt(pdb: str, pdbqt: str):
    """Rigid receptor PDBQT, hydrogens added (the recipe of the receptor audit, 2026-12-07)."""
    subprocess.run(["obabel", pdb, "-O", pdbqt, "-xr", "-h"], check=True, capture_output=True)


def prepare(protein: str, target: Target, proteins_dir: str, source: str = None) -> dict:
    """Write the receptor files of one protein. Returns the provenance dict."""
    source = source or fetch(target.pdb)
    lines = open(source, errors="replace").read().splitlines()
    protein_part = protein_lines(lines, target.chain)
    if len(protein_part) < 500:
        raise ValueError(f"{target.pdb} chain {target.chain}: only {len(protein_part)} protein atoms")
    ligand_xyz = ligand_coordinates(lines, target.chain, target.ligand)
    box = box_from_ligand(ligand_xyz)
    folder = os.path.join(proteins_dir, protein)
    structures = os.path.join(folder, f"{protein}_structures")
    os.makedirs(structures, exist_ok=True)
    pdb_path = os.path.join(structures, f"{target.receptor}.pdb")
    with open(pdb_path, "w") as f:
        f.write("\n".join(protein_part) + "\nEND\n")
    pdbqt_path = os.path.join(structures, f"{target.receptor}.pdbqt")
    to_pdbqt(pdb_path, pdbqt_path)
    with open(os.path.join(structures, f"{target.receptor}_pocket.pdb"), "w") as f:       # GenScore input (oracles/)
        f.write("\n".join(pocket_lines(protein_part, ligand_xyz)) + "\nEND\n")
    box_path = os.path.join(folder, f"{protein}_box.txt")
    backup = os.path.join(folder, f"{protein}_box_{target.legacy}.txt")
    if os.path.exists(box_path) and not os.path.exists(backup):
        shutil.copy(box_path, backup)
    with open(box_path, "w") as f:
        f.write(box_text(box))
    numbers = [int(x[22:26]) for x in protein_part if x[12:16].strip() == "CA"]
    title = next((x[10:].strip() for x in lines if x.startswith("TITLE")), "")
    provenance = {"protein": protein, "pdb": target.pdb, "chain": target.chain, "ligand_for_box": target.ligand,
                  "note": target.note, "title": title, "residues": [min(numbers), max(numbers)], "n_residues": len(numbers),
                  "gaps_after_residue": residue_gaps(protein_part), "box": box, "obabel": obabel_version(),
                  "prepared": datetime.date.today().isoformat(), "receptor_file": f"{target.receptor}.pdbqt"}
    with open(os.path.join(structures, f"{target.receptor}.json"), "w") as f:
        json.dump(provenance, f, indent=1)
    logger.info("%s: %s chain %s (%d residues, %d gaps), box centre %s size %s", protein, target.pdb, target.chain,
                len(numbers), len(provenance["gaps_after_residue"]), box["center"], box["size"])
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--protein", nargs="+", default=list(BASE_PROTEINS), choices=sorted(TARGETS),
                        help="default: the three base proteins; the variants are named explicitly or with --all")
    parser.add_argument("--all", action="store_true", help="the base proteins and every variant")
    parser.add_argument("--proteins-dir", default="data/proteins")
    parser.add_argument("--pdb", help="use another PDB entry for the (single) protein given (try an alternative)")
    parser.add_argument("--chain")
    parser.add_argument("--ligand")
    parser.add_argument("--receptor", help="receptor file stem for the alternative")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for protein in (sorted(TARGETS) if args.all else args.protein):
        target = TARGETS[protein]
        if args.pdb:
            target = dataclasses.replace(target, pdb=args.pdb, chain=args.chain or target.chain, ligand=args.ligand or target.ligand,
                                         receptor=args.receptor or f"{protein}_{args.pdb.lower()}", note="alternative")
        prepare(protein, target, args.proteins_dir)


if __name__ == "__main__":
    main()
