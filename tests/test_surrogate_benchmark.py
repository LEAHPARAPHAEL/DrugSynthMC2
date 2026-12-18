"""evaluation.surrogates: the statistics of compare.py (the model environments are not part of the test suite)."""

import numpy as np

from evaluation.surrogates import compare, label_oracles, sequences


def test_auroc_and_ties():
    assert compare.auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert compare.auroc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == 0.0
    assert compare.auroc([0.5, 0.5, 0.5, 0.5], [False, True, False, True]) == 0.5
    assert np.isnan(compare.auroc([1, 2], [True, True]))


def test_partial_spearman_removes_a_shared_cause():
    rng = np.random.default_rng(0)
    size = rng.normal(size=400)
    a = size + 0.3 * rng.normal(size=400)
    b = size + 0.3 * rng.normal(size=400)
    assert compare.spearman(a, b) > 0.8
    assert abs(compare.partial_spearman(a, b, size)) < 0.15


def test_top_overlap_and_bootstrap():
    x = np.arange(100.0)
    assert compare.top_overlap(x, x) == 1.0
    assert compare.top_overlap(x, -x) == 0.0
    estimate, low, high = compare.bootstrap(compare.spearman, x, x + np.random.default_rng(1).normal(size=100) * 10, n=200)
    assert low <= estimate <= high


def test_sequence_extraction(tmp_path):
    pdb = tmp_path / "r.pdbqt"
    pdb.write_text("ATOM      1  N   ALA A   1       0.0 0.0 0.0\n"
                   "ATOM      2  CA  ALA A   1       0.0 0.0 0.0\n"
                   "ATOM      3  CA  GLY A   2       0.0 0.0 0.0\n"
                   "HETATM    4  CA  CA  A   3       0.0 0.0 0.0\n"
                   "ATOM      5  CA  HIE A   4       0.0 0.0 0.0\n")
    assert sequences.sequence_of(str(pdb)) == "AGXH"        # one letter per CA atom; an unknown residue name (a calcium ion) is X


def test_pick_interleaves_the_first_of_every_source():
    rows = [{"source": "a", "smiles": str(i)} for i in range(5)] + [{"source": "b", "smiles": f"b{i}"} for i in range(5)]
    picked = label_oracles.pick(rows, 2)
    assert [r["smiles"] for r in picked] == ["0", "b0", "1", "b1"]


def test_dude_cleaning_neutralizes_and_keeps_stereo():
    from evaluation.surrogates import dude
    assert dude.clean("C[NH3+]") == "CN"
    assert dude.clean("C[C@H](N)C(=O)[O-].[Na+]") == "C[C@H](N)C(=O)O"
    assert dude.clean("C[N+](C)(C)C") is None               # a permanent cation stays charged: rejected
    assert dude.clean("not a smiles") is None


def test_finetune_split_keeps_scaffolds_together_and_labels_scale():
    from evaluation.surrogates.finetune import data, run
    rows = [{"smiles": f"m{i}", "scaffold": f"s{i % 40}", "pchembl": 5.0 + (i % 7), "heavy_atoms": 20} for i in range(400)]
    train, val, test = data.split(rows, 3)
    assert len(train) + len(val) + len(test) == 400
    scaffolds = [{r["scaffold"] for r in part} for part in (train, val, test)]
    assert not (scaffolds[0] & scaffolds[1]) and not (scaffolds[0] & scaffolds[2]) and not (scaffolds[1] & scaffolds[2])
    assert data.split(rows, 3)[2] == test and data.split(rows, 4)[2] != test        # deterministic per seed
    assert np.allclose(run.unscale(run.scale([2.0, 6.0, 10.0])), [2.0, 6.0, 10.0]) and list(run.scale([2.0, 10.0])) == [-1.0, 1.0]
    test_rows = [{"pchembl": v} for v in (8.0, 7.5, 5.0, 4.5)]
    rho, a_decoy, a_weak = run.metrics([9, 8, 3, 2], test_rows, np.array([1.0, 0.0, -1.0]))
    assert rho > 0.9 and a_decoy == 1.0 and a_weak == 1.0
