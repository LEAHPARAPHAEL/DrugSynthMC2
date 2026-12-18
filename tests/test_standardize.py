"""preprocessing.standardize: the standardization steps, the merge of several sources, the config."""

import csv
import os
import re

import pytest
from rdkit import Chem

from preprocessing.standardize import StandardizeConfig, run, standardize_smiles


def key_of(smiles):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)).split("-")[0]


CONFIG = StandardizeConfig()


def ok(smiles):
    result, reason = standardize_smiles(smiles, CONFIG)
    assert reason is None, reason
    return result


def reason_of(smiles, config=CONFIG):
    result, reason = standardize_smiles(smiles, config)
    assert result is None
    return reason


def test_aromatic_input_becomes_kekule():
    result = ok("O=C(O)c1ccc(NC(=O)[C@H](Cc2ccc(O)cc2)NC(=O)c2ccccc2)cc1")
    assert not re.search("[cnos]", result.smiles)                 # no aromatic atoms
    assert "@" not in result.smiles                               # no stereo
    assert result.key == key_of("O=C(O)c1ccc(NC(=O)C(Cc2ccc(O)cc2)NC(=O)c2ccccc2)cc1")


def test_stereo_and_isotopes_are_removed():
    assert ok("N[C@@H](C)C(=O)O").smiles == ok("NC(C)C(=O)O").smiles == ok("N[C@H](C)C(=O)O").smiles
    assert ok("[13CH3]CCCCO").smiles == ok("CCCCCO").smiles
    assert ok("C/C=C/CCCC").smiles == ok("C/C=C\\CCCC").smiles


def test_largest_fragment_and_neutralization():
    assert ok("CCCCCN.Cl").smiles == ok("CCCCCN").smiles          # salt: the counter-ion goes
    assert ok("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]").key == key_of("CC(=O)Oc1ccccc1C(=O)O")
    assert ok("[NH3+]CCCCC(=O)[O-]").key == key_of("NCCCCC(=O)O")  # zwitterion


def test_nitro_and_n_oxide_keep_their_charges():
    assert "[N+](=O)[O-]" in ok("CCCCC[N+](=O)[O-]").smiles
    assert ok("[O-][n+]1ccc(CC)cc1").key == key_of("[O-][n+]1ccc(CC)cc1")


def test_charge_separated_sulfoxide_is_the_neutral_one():
    assert ok("CCCC[S+]([O-])CCC").smiles == ok("CCCCS(=O)CCC").smiles


@pytest.mark.parametrize("smiles, reason", [
    ("", "empty-smiles"),
    ("   ", "empty-smiles"),
    ("this is not smiles", "unparsable"),
    ("CCCCCBr", "element:Br"),
    ("CCCCCOP(=O)(O)O", "element:P"),
    ("CCCCC[N+](C)(C)C", "charged"),                              # permanent cation
    ("CCCCC[CH2]", "radical"),
    ("CCO", "too-small"),
    ("C" * 70, "too-heavy"),
])
def test_rejections(smiles, reason):
    assert reason_of(smiles) == reason


def test_limits_come_from_the_config():
    assert reason_of("CCCCCBr", StandardizeConfig(allowed_elements=["C", "N", "O"])) == "element:Br"
    assert standardize_smiles("CCCCCBr", StandardizeConfig(allowed_elements=["C", "Br"]))[1] is None
    assert reason_of("CCCCC[N+](=O)[O-]", StandardizeConfig(allowed_charged_groups={})) == "charged"
    assert reason_of("CCCCCCC", StandardizeConfig(min_heavy_atoms=8)) == "too-small"


def test_output_smiles_reparse_to_the_same_molecule():
    for smiles in ["c1ccc2[nH]ccc2c1CCN", "CC1=CC(=O)C=CC1=O", "O=S(=O)(N)c1ccc(cc1)C(F)(F)F"]:
        result = ok(smiles)
        assert key_of(result.smiles) == result.key


def write_csv(path, header, rows, delimiter=","):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerow(header)
        writer.writerows(rows)


def test_sources_are_merged_and_rejects_reported(tmp_path):
    write_csv(tmp_path / "a.csv", ["id", "smi", "kind", "phase"], [
        ["A1", "CCCCCN.Cl", "small", "4.0"],
        ["A2", "c1ccccc1CCCC", "small", "2.0"],
        ["A3", "CCCCCCBr", "small", "3.0"],
        ["A4", "CCCCCCCCCCCC", "polymer", "1.0"],                  # excluded by `where`
        ["A5", "NC(=O)CCCCC", "small", "-1.0"],
    ], delimiter=";")
    write_csv(tmp_path / "b.csv", ["ChEMBL ID", "SMILES", "Name"], [
        ["B1", "NCCCCC", "pentylamine"],                           # same molecule as A1
        ["B2", "C1=CC=CC=C1CCCC", "butylbenzene"],                 # same as A2, other spelling
        ["B3", "OCCCCCCC", "heptanol"],
    ])
    config = StandardizeConfig(
        sources=[
            dict(path=str(tmp_path / "a.csv"), label="a", delimiter=";", smiles_column="smi", id_column="id",
                 phase_column="phase", where={"kind": ["small"]}),
            dict(path=str(tmp_path / "b.csv"), label="b", smiles_column="SMILES", id_column="ChEMBL ID",
                 name_column="Name"),
        ],
        output=str(tmp_path / "out.csv"), rejected=str(tmp_path / "rej.csv"))
    summary = run(config)

    out = {r["inchikey14"]: r for r in csv.DictReader(open(config.output))}
    assert len(out) == 4 == summary["unique_molecules"]
    pentylamine = out[key_of("NCCCCC")]
    assert (pentylamine["sources"], pentylamine["ids"], pentylamine["phase"], pentylamine["name"]) == \
        ("a;b", "A1;B1", "4", "pentylamine")
    assert out[key_of("CCCCc1ccccc1")]["sources"] == "a;b" and out[key_of("CCCCc1ccccc1")]["phase"] == "2"
    assert out[key_of("NC(=O)CCCCC")]["phase"] == ""               # -1 = unknown
    assert out[key_of("OCCCCCCC")]["sources"] == "b"

    rejected = list(csv.DictReader(open(config.rejected)))
    assert [(r["source"], r["id"], r["reason"]) for r in rejected] == [("a", "A3", "element:Br")]
    assert summary["sources"]["a"]["skipped_by_where"] == 1
    assert summary["sources"]["b"]["duplicate-of-earlier"] == 2
    assert summary["by_source_combination"] == {"a;b": 2, "a": 1, "b": 1}


def test_missing_column_is_a_clear_error(tmp_path):
    write_csv(tmp_path / "a.csv", ["x"], [["CCCCCC"]])
    config = StandardizeConfig(sources=[dict(path=str(tmp_path / "a.csv"), label="a", smiles_column="SMILES")],
                               output=str(tmp_path / "o.csv"), rejected=str(tmp_path / "r.csv"))
    with pytest.raises(ValueError, match="not found"):
        run(config)


def test_config_validation_and_yaml_reference():
    with pytest.raises(ValueError, match="unknown key"):
        StandardizeConfig.from_dict({"max_weight": 5})
    with pytest.raises(ValueError, match="unknown key"):
        StandardizeConfig(sources=[dict(path="x", label="x", smiles_column="s", delimeter=";")])
    with pytest.raises(ValueError, match="unique"):
        StandardizeConfig(sources=[dict(path="x", label="x", smiles_column="s")] * 2)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert StandardizeConfig.from_yaml(os.path.join(root, "configs", "standardize.yml")) == StandardizeConfig()
