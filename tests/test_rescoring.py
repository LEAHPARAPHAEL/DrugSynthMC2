"""evaluation.rescoring: the pure helpers (pocket extraction, box file, per-pose tables, ensembles)."""

import numpy as np

from evaluation.rescoring import compare, prepare


def atom_line(serial, resname, resseq, x):
    return f"ATOM  {serial:5d}  CA  {resname} A{resseq:4d}    {x:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00           C\n"


def test_pocket_keeps_whole_residues_within_radius():
    receptor = [atom_line(1, "ALA", 1, 0.0), atom_line(2, "GLY", 2, 5.0), atom_line(3, "SER", 3, 30.0)]
    lines = prepare.pocket(receptor, np.array([[8.0, 0.0, 0.0]]), 10.0)
    assert {l[17:20] for l in lines} == {"ALA", "GLY"}


def test_read_box(tmp_path):
    path = tmp_path / "box.txt"
    path.write_text("center_x = 1.5\ncenter_y = 2\ncenter_z = 3\n\nsize_x = 10\nsize_y = 11\nsize_z = 12\nexhaustiveness = 32\n")
    assert prepare.read_box(str(path)) == {"center": [1.5, 2.0, 3.0], "size": [10.0, 11.0, 12.0]}


def test_per_pose_orders_poses_and_ensemble_needs_every_model(tmp_path):
    path = tmp_path / "pred.csv"
    path.write_text("ligand,pose,model,total\nm3,1,a,-2\nm3,0,a,-1\nm3,0,b,-3\nm3,1,b,-5\nm4,0,a,-1\n")
    table = compare.per_pose(str(path), "model", "total", sign=-1.0)
    assert table[3]["a"] == [1.0, 2.0]
    ens = compare.mean_models(table, ["a", "b"])
    assert list(ens) == [3] and list(ens[3]) == [2.0, 3.5]


def test_agreement_percentile_and_by_smiles():
    from evaluation.rescoring import agreement

    assert list(agreement.percentile([10.0, 30.0, 20.0])) == [0.0, 1.0, 0.5]
    molecules = [{"smiles": "CC"}, {"smiles": "CCO"}]
    # ligand indices beyond the molecule list are dropped
    assert agreement.by_smiles({0: 1.0, 1: 2.0, 5: 9.0}, molecules) == {"CC": 1.0, "CCO": 2.0}


def test_agreement_method_scores_orients_every_tool(tmp_path):
    from evaluation.rescoring import agreement

    (tmp_path / "docked").mkdir()  # no GNINA poses: that tool just gives no scores
    (tmp_path / "pred_genscore.csv").write_text(
        "ligand,pose,model,score\nm0,0,a,10\nm0,1,a,99\nm1,0,a,20\nm0,0,b,30\nm1,0,b,40\n"
    )
    (tmp_path / "pred_pignet2.csv").write_text(
        "ligand,pose,model,total,vdw,hbond,metal,hydrophobic,dummy\n"
        + "".join(f"m{i},0,pda_{k},{-5.0 - i},0,0,0,0,0\n" for i in range(2) for k in range(4))
    )
    scores = agreement.method_scores(str(tmp_path), ["a", "b", "c"])
    # a model that is missing for some ligand ("c") is not used; the mean runs over the models every ligand has
    assert scores["GenScore (mean of 2 models)"] == {0: 20.0, 1: 30.0}
    # PIGNet2 energies are LOWER = stronger, so the score is their negative
    assert scores["PIGNet2 ensemble"] == {0: 5.0, 1: 6.0}


def test_unidock_poses_are_written_onto_the_molecule_in_sdf_order(tmp_path):
    """The PDBQT lists the atoms root first (not in SDF order); the poses must still land on the right atoms."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from evaluation.rescoring import dock_unidock

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    sdf = tmp_path / "m0.sdf"
    Chem.MolToMolFile(mol, str(sdf))
    xyz = mol.GetConformer().GetPositions()
    kinds = {"C": "C ", "O": "OA"}

    def line(serial, atom, position):
        x, y, z = position
        return (f"ATOM  {serial:5d} {atom:>2}   UNL     1    {x:8.3f}{y:8.3f}{z:8.3f}  0.00  0.00    +0.000 {kinds[atom]}\n")

    order = [2, 0, 1]  # PDBQT order: O, C, C  (SDF order is C, C, O)
    (tmp_path / "in.pdbqt").write_text("".join(line(k + 1, "CCO"[i], xyz[i]) for k, i in enumerate(order)))
    shifted = xyz[:3] + 10.0
    (tmp_path / "out.pdbqt").write_text(
        "MODEL 1\nREMARK VINA RESULT:    -7.500      0.000      0.000\n"
        + "".join(line(k + 1, "CCO"[i], shifted[i]) for k, i in enumerate(order)) + "ENDMDL\n")
    poses = dock_unidock.read_poses(str(tmp_path / "out.pdbqt"))
    assert [a[0] for a in poses[0][1]] == ["O", "C", "C"] and poses[0][0] == -7.5
    assert dock_unidock.write_sdf(str(sdf), str(tmp_path / "in.pdbqt"), poses, str(tmp_path / "docked.sdf")) == 1
    written = next(iter(Chem.SDMolSupplier(str(tmp_path / "docked.sdf"))))
    assert [a.GetSymbol() for a in written.GetAtoms()] == ["C", "C", "O"]
    assert abs(written.GetConformer().GetPositions() - shifted).max() < 2e-3
    assert written.GetProp("unidock_affinity") == "-7.500"


def test_prepare_variants_flat_removes_stereo():
    from evaluation.rescoring import prepare_variants
    assert prepare_variants.flat("C[C@H](N)C(=O)O") == prepare_variants.flat("C[C@@H](N)C(=O)O")
    assert "@" not in prepare_variants.flat("C[C@H](N)/C=C/C")


def test_prepare_variants_rdkit_seed_changes_the_conformer(tmp_path):
    from rdkit import Chem
    from evaluation.rescoring import prepare_variants
    (tmp_path / "ligands").mkdir()
    for seed in (0, 2):
        out = tmp_path / f"s{seed}"
        (out / "ligands").mkdir(parents=True)
        assert prepare_variants.prepare_rdkit((0, "CCCCOc1ccccc1", str(out), seed)) == (0, "ok")
    a, b = (Chem.MolFromMolFile(str(tmp_path / f"s{s}" / "ligands" / "m0.sdf"), removeHs=False) for s in (0, 2))
    assert a.GetNumAtoms() == b.GetNumAtoms()
    assert abs(a.GetConformer().GetPositions() - b.GetConformer().GetPositions()).max() > 0.01


def test_compare_prep_paired_difference():
    from evaluation.rescoring import compare_prep
    rng = np.random.default_rng(0)
    positive = np.array([True] * 30 + [False] * 30)
    score = rng.normal(size=60) + positive
    estimate, low, high = compare_prep.paired_difference(score, score, positive)
    assert estimate == 0 and low == 0 and high == 0
    worse = rng.normal(size=60)
    estimate, low, high = compare_prep.paired_difference(score, worse, positive)
    assert low <= estimate <= high and estimate > 0
    e, lo, hi = compare_prep.interval(score, positive)
    assert lo <= e <= hi
