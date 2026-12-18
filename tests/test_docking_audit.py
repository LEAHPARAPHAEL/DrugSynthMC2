"""evaluation.docking_audit: geometry helpers, the symmetry-aware pose RMSD, box files, the analysis of docking labels."""

import csv
import os

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from evaluation.docking_audit import analyse as A
from evaluation.docking_audit import redock as R
from evaluation.docking_audit import structures as S
from evaluation.docking_audit import variants as Vr


def embedded(smiles, seed=1):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


def moved(mol, shift):
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i in range(out.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + shift[0], p.y + shift[1], p.z + shift[2]))
    return out


def test_kabsch_recovers_a_rigid_motion():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(30, 3))
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    target = points @ rotation.T + np.array([1.0, -2.0, 3.0])
    r, t = S.kabsch(points, target)
    assert np.allclose(points @ r.T + t, target, atol=1e-8)


def test_rmsd_is_zero_for_the_same_pose_and_the_shift_otherwise():
    mol = embedded("CC(O)c1ccccc1")
    assert R.symmetric_rmsd(mol, mol) == pytest.approx(0.0, abs=1e-6)
    assert R.symmetric_rmsd(moved(mol, (3.0, 0, 0)), mol) == pytest.approx(3.0, abs=1e-6)


def test_rmsd_ignores_the_labelling_of_symmetric_atoms():
    # two atom orders of the same para-substituted ring: the flip is not an error
    a = embedded("Fc1ccc(Cl)cc1")
    b = Chem.RenumberAtoms(a, list(reversed(range(a.GetNumAtoms()))))
    assert R.symmetric_rmsd(b, a) == pytest.approx(0.0, abs=1e-6)
    # a 180-degree flip of a symmetric ring is no error: the flipped pose matches through an automorphism of the graph
    ring = embedded("Oc1ccc(O)cc1")
    conf = ring.GetConformer()
    positions = conf.GetPositions()
    axis = positions[[a_.GetIdx() for a_ in ring.GetAtoms() if a_.GetSymbol() == "O"]]
    direction = (axis[1] - axis[0]) / np.linalg.norm(axis[1] - axis[0])
    centre = axis.mean(0)
    flipped = Chem.Mol(ring)
    for i, p in enumerate(positions):
        v = p - centre
        parallel = np.dot(v, direction) * direction
        flipped.GetConformer().SetAtomPosition(i, tuple(centre + parallel - (v - parallel)))     # rotation by pi about the O-O axis
    assert R.symmetric_rmsd(flipped, ring) < 0.35


def test_read_box(tmp_path):
    path = tmp_path / "box.txt"
    path.write_text("center_x = 2.5\ncenter_y = -0.4\ncenter_z = -14.5\n\nsize_x = 15\nexhaustiveness = 32")
    box = R.read_box(str(path))
    assert box["center_x"] == 2.5 and box["size_x"] == 15 and box["exhaustiveness"] == 32


def test_pose_centroid_uses_the_first_mode_and_heavy_atoms(tmp_path):
    def atom(i, x, element):
        return f"ATOM  {i:5d}  C   UNL     1    {x:8.3f}{0:8.3f}{0:8.3f}  0.00  0.00    +0.000 {element:<2s}\n"

    path = tmp_path / "out.pdbqt"
    path.write_text("MODEL 1\n" + atom(1, 0.0, "C") + atom(2, 2.0, "OA") + atom(3, 99.0, "HD") + "ENDMDL\n"
                    "MODEL 2\n" + atom(1, 50.0, "C") + "ENDMDL\n")
    assert Vr.pose_centroid(str(path)) == pytest.approx([1.0, 0.0, 0.0])


def test_affinities_are_read_in_mode_order(tmp_path):
    path = tmp_path / "out.pdbqt"
    path.write_text("MODEL 1\nREMARK VINA RESULT:    -8.1      0.000      0.000\nENDMDL\n"
                    "MODEL 2\nREMARK VINA RESULT:    -7.5      1.000      2.000\nENDMDL\n")
    assert R.affinities(str(path)) == [-8.1, -7.5]


def labels_for(variant, affinities, smiles):
    return [{"smiles": s, "variant": variant, "affinity": str(a), "pocket_distance": "1.0", "seconds": "1"}
            for s, a in zip(smiles, affinities)]


def test_analyse_separates_a_signal_from_size():
    smiles = ["CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO", "CCCCCCCO", "c1ccccc1", "c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC"]
    classes = {s: ("active" if i % 2 == 0 else "decoy") for i, s in enumerate(smiles)}
    heavy = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles]
    # a score that is only size: affinity falls with the heavy-atom count
    size_only = labels_for("v", [-0.5 * h for h in heavy], smiles)
    row = A.analyse(size_only, classes)[0]
    assert row["size correlation"] == pytest.approx(1.0)
    assert row["positive"] == 0.0 and row["failed"] == 0
    # after removing size nothing is left (AUROC about 0.5 with exact ties of the residual)
    assert abs(row["AUROC size-corrected"][0] - 0.5) < 0.3
    # a score that is the class: actives -9, decoys -4
    perfect = labels_for("p", [-9.0 if classes[s] == "active" else -4.0 for s in smiles], smiles)
    assert A.analyse(perfect, classes)[0]["AUROC"][0] == 1.0


def test_analyse_counts_failures_positives_and_off_pocket_poses():
    smiles = ["CCO", "CCCO", "CCCCO", "CCCCCO"]
    labels = labels_for("v", [-5.0, 1.2, float("nan"), -6.0], smiles)
    labels[0]["pocket_distance"] = "12.0"
    row = A.analyse(labels, {})[0]
    assert row["failed"] == 1
    assert row["positive"] == pytest.approx(1 / 3)
    assert row["off pocket"] == pytest.approx(1 / 3)
    assert "AUROC" not in row
    assert "| v |" in A.table([row])


def test_a_crystal_ligand_is_carried_into_the_receptor_frame():
    cached = os.path.join(S.CACHE, "2AM9.pdb")
    receptor = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data/proteins/ar/ar_structures/ar_ap.pdb")
    if not (os.path.exists(cached) and os.path.exists(receptor)):
        pytest.skip("needs the cached PDB entry 2AM9 and the shipped receptor")
    mol, smiles, fit = S.crystal_ligand("2AM9", "TES", "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O", S.read_atoms(receptor))
    assert mol.GetNumHeavyAtoms() == 21 and Chem.MolFromSmiles(smiles).GetNumHeavyAtoms() == 21
    assert fit["ca_rmsd_core"] < 1.0 and fit["offset"] == -1
    assert "@" in smiles                        # the stereochemistry comes from the coordinates
