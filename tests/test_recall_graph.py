"""evaluation.recall_graph: the config file equals the defaults, the restriction to the search's atoms, and a small end-to-end run."""

import os

import pytest

from evaluation.recall_graph import RecallConfig, load_dataset, read_smiles, run


def test_config_file_equals_defaults():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert RecallConfig.from_yaml(os.path.join(root, "configs", "recall_graph.yml")) == RecallConfig()


def test_unknown_key_and_bad_dataset_are_errors(tmp_path):
    path = tmp_path / "bad.yml"
    path.write_text("sampel: 5\n")
    with pytest.raises(ValueError, match="unknown key"):
        RecallConfig.from_yaml(str(path))
    with pytest.raises(ValueError, match="needs `name` and `files`"):
        RecallConfig(datasets=[{"name": "x"}])


def test_read_smiles_csv_and_ism(tmp_path):
    (tmp_path / "a.csv").write_text("smiles,other\nCCO,1\nCCN,2\n")
    (tmp_path / "b.ism").write_text("CCC ZINC1\nCCCC ZINC2\n\n")
    assert read_smiles(str(tmp_path / "a.csv")) == ["CCO", "CCN"]
    assert read_smiles(str(tmp_path / "b.ism")) == ["CCC", "CCCC"]


def test_restriction_to_allowed_atoms_counts_the_reasons(tmp_path):
    (tmp_path / "s.csv").write_text("smiles\nCCCCCO\nOCCCCC\nCCCCCBr\nCCCCC[N+](C)(C)C\nCC(=O)Nc1ccc(O)cc1\nCCCCP(C)C\n")
    kept, removed, rows = load_dataset({"name": "s", "files": [str(tmp_path / "s.csv")]}, RecallConfig())
    assert rows == 6
    assert len(kept) == 2                                              # pentanol (once) and paracetamol
    assert removed["element:Br"] == 1 and removed["element:P"] == 1 and removed["duplicate"] == 1 and removed["charged"] == 1


def test_small_end_to_end_run(tmp_path):
    reference = tmp_path / "reference.csv"
    reference.write_text("smiles\n" + "\n".join(["CCCCCC", "CC(=O)Nc1ccc(O)cc1", "Cc1ccc2[nH]ccc2c1", "CCCCCCCBr", "CCCCCCCCCC"] * 3) + "\n")
    (tmp_path / "set.csv").write_text("smiles\nCC(=O)Nc1ccc(O)cc1\nCCCCCCCCCC\nCCCCCCCBr\nCCCCCC\n")
    config = RecallConfig(datasets=[{"name": "toy", "files": [str(tmp_path / "set.csv")]}],
                          variants=[{"name": "a", "graph": {"min_mol_weight": 60.0}}],
                          graph={"reference": str(reference), "min_count": 2, "cache_dir": str(tmp_path / "cache")},
                          workers=1, sample=None, output_dir=str(tmp_path / "out"))
    summary = run(config)
    toy = summary["sets"]["toy"]
    assert toy["rows"] == 4 and toy["eligible"] == 3 and toy["removed"] == {"element:Br": 1}
    assert toy["variants"]["a"]["built"] >= 0.6
    for name in ("report.md", "summary.json", "recall.csv"):
        assert (tmp_path / "out" / name).exists()
