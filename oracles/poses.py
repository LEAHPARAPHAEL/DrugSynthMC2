"""Uni-Dock output PDBQT -> RDKit molecules (moved here from evaluation/rescoring/dock_unidock.py, 2026-12-10).

The PDBQT lists the atoms root first (torsion tree), not in the order of the SDF the ligand was made from, so the poses
are written back onto the input molecule by matching atoms through the input coordinates.
"""

from rdkit import Chem
from rdkit.Geometry import Point3D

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


def poses_to_mols(template, input_pdbqt, poses):
    """The poses as heavy-atom RDKit molecules (property `unidock_affinity`, kcal/mol), written onto `template` (the input
    molecule with hydrogens). Atoms are matched by their input coordinates, because the PDBQT order differs from the
    SDF order. A pose that does not have the input's atoms (element by element) is skipped."""
    template = Chem.RemoveHs(template)
    input_atoms = read_input_atoms(input_pdbqt)
    mapping = atom_map(template, input_atoms)
    mols = []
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
        mols.append(mol)
    return mols


def write_sdf(template_path, input_pdbqt, poses, out_path):
    """`poses_to_mols` of an SDF template written to `out_path`; returns the pose count."""
    template = Chem.MolFromMolFile(template_path, removeHs=False, sanitize=True)
    mols = poses_to_mols(template, input_pdbqt, poses)
    writer = Chem.SDWriter(out_path)
    for mol in mols:
        writer.write(mol)
    writer.close()
    return len(mols)
