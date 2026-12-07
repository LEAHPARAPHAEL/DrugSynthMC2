"""Protein structures for the docking audit: download, parse, superpose onto the docked receptor, crystal ligands.

Everything works in the frame of the receptor the search docks (`data/proteins/ar/ar_structures/ar_ap.pdb`): a holo
structure from the PDB is superposed on it (CA atoms, matched by sequence because the residue numbers differ by an offset)
and its ligand is carried along, so "where the crystal ligand sits" can be compared with the docking box and with poses.
"""

import os
import urllib.request

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

CACHE = os.path.expanduser("~/.cache/dsmc-benchmark/pdb")
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
         "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
         "TYR": "Y", "VAL": "V"}


def fetch(code: str) -> str:
    """Path of the PDB entry `code` (downloaded from RCSB once). Text only; it is never executed."""
    path = os.path.join(CACHE, f"{code.upper()}.pdb")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        with urllib.request.urlopen(f"https://files.rcsb.org/download/{code.upper()}.pdb", timeout=60) as response:
            data = response.read()
        with open(path, "wb") as f:
            f.write(data)
    return path


def read_atoms(path: str, chain: str = "A") -> list:
    """Atoms of one chain (first alternate location): dicts with record, name, res, num, xyz, element, line."""
    atoms = []
    with open(path) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")) or line[21] != chain or line[16] not in " A":
                continue
            atoms.append({"het": line.startswith("HETATM"), "name": line[12:16].strip(), "res": line[17:20].strip(),
                          "num": int(line[22:26]), "xyz": np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
                          "element": (line[76:78].strip() or line[12:16].strip()[0]).upper(), "line": line})
    return atoms


def kabsch(moving: np.ndarray, fixed: np.ndarray):
    """Rotation and translation (R, t) minimising |R p + t - q| over the point pairs."""
    pc, qc = moving.mean(0), fixed.mean(0)
    u, _, vt = np.linalg.svd((moving - pc).T @ (fixed - qc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, d]) @ u.T
    return rotation, qc - rotation @ pc


def _sequence(atoms):
    return {a["num"]: THREE.get(a["res"], "X") for a in atoms if a["name"] == "CA" and not a["het"]}


def superpose(holo: list, receptor: list) -> dict:
    """The transform that carries `holo` atoms into the frame of `receptor`: {rotation, translation, offset, ca_rmsd,
    matched}. Residues are matched by sequence (best constant numbering offset); the fit is trimmed (worst 15 % of the
    pairs dropped, five times) so a moving helix does not drag the core."""
    s_holo, s_rec = _sequence(holo), _sequence(receptor)
    offset = max(range(-8, 9), key=lambda o: sum(s_rec[k] == s_holo.get(k + o) for k in s_rec))
    ca_holo = {a["num"] - offset: a["xyz"] for a in holo if a["name"] == "CA" and not a["het"]}
    ca_rec = {a["num"]: a["xyz"] for a in receptor if a["name"] == "CA"}
    common = sorted(k for k in set(ca_holo) & set(ca_rec) if s_rec.get(k) == s_holo.get(k + offset))
    p, q = np.array([ca_holo[k] for k in common]), np.array([ca_rec[k] for k in common])
    keep = np.arange(len(common))
    for _ in range(5):
        rotation, translation = kabsch(p[keep], q[keep])
        deviation = np.linalg.norm(p @ rotation.T + translation - q, axis=1)
        keep = np.where(deviation <= np.percentile(deviation, 85))[0]
    rotation, translation = kabsch(p[keep], q[keep])
    deviation = np.linalg.norm(p @ rotation.T + translation - q, axis=1)
    return {"rotation": rotation, "translation": translation, "offset": offset, "matched": len(common),
            "ca_rmsd_core": float(np.sqrt(np.mean(deviation[keep] ** 2))), "ca_rmsd_all": float(np.sqrt(np.mean(deviation ** 2))),
            "residues": common, "deviation": deviation}


def transform(xyz: np.ndarray, fit: dict) -> np.ndarray:
    return xyz @ fit["rotation"].T + fit["translation"]


def crystal_ligand(code: str, resname: str, template_smiles: str, receptor_atoms: list):
    """(RDKit molecule with 3D coordinates in the receptor frame, isomeric SMILES, fit). Bond orders come from the
    stereo-free `template_smiles`; the stereochemistry is read from the crystal coordinates."""
    path = fetch(code)
    holo = read_atoms(path)
    fit = superpose(holo, receptor_atoms)
    ligand = [a for a in holo if a["het"] and a["res"] == resname and a["element"] != "H"]
    if not ligand:
        raise ValueError(f"{code}: no ligand {resname} in chain A")
    rows = []
    for i, a in enumerate(ligand, 1):
        x, y, z = transform(a["xyz"], fit)
        rows.append(f"HETATM{i:5d} {a['name']:<4s} {resname:>3s} A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {a['element']:>2s}")
    mol = Chem.MolFromPDBBlock("\n".join(rows) + "\nEND\n", sanitize=False, removeHs=False, proximityBonding=True)
    template = Chem.MolFromSmiles(template_smiles)
    mol = AllChem.AssignBondOrdersFromTemplate(template, mol)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol, Chem.MolToSmiles(Chem.RemoveHs(mol)), fit


def pocket_residues(code: str, resname: str, fit: dict, cutoff: float = 4.5) -> list:
    """Residue numbers (receptor numbering) with a heavy atom within `cutoff` of the ligand in the holo structure."""
    holo = read_atoms(fetch(code))
    ligand = np.array([a["xyz"] for a in holo if a["het"] and a["res"] == resname and a["element"] != "H"])
    return sorted({a["num"] - fit["offset"] for a in holo if not a["het"] and a["element"] != "H"
                   and np.min(np.linalg.norm(ligand - a["xyz"], axis=1)) < cutoff})
