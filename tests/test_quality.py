"""evaluation.quality (Tier 0 of the molecule-quality benchmark): file reading, per-run metrics, aggregation, the driver."""

import csv
import json
import math
import os

import pytest

from evaluation import quality as Q
from evaluation.quality import QualityConfig, Reference, cell, read_smiles, run, run_metrics, summarize

DRUGS = ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)Nc1ccc(O)cc1",
         "OC(=O)c1ccccc1O", "CCN(CC)CCNC(=O)c1ccc(N)cc1", "c1ccc2[nH]ccc2c1", "CC(C)NCC(O)COc1cccc2ccccc12"]


def write(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return str(path)


def config(tmp_path, **overrides):
    drugs = write(tmp_path / "drugs.csv", ["smiles,name"] + [f"{s},d{i}" for i, s in enumerate(DRUGS)])
    ligands = write(tmp_path / "ligands.csv", ["smiles,pchembl"] + [f"{s},6.0" for s in DRUGS[:5]])
    values = dict(output_dir=str(tmp_path / "out"), sample_size=6, reference_runs=2, distribution_sample=50,
                  references={"drugs": drugs, "ar_ligands": ligands})
    values.update(overrides)
    return QualityConfig(**values)


def test_default_config_matches_the_shipped_file():
    root = os.path.dirname(os.path.dirname(__file__))
    assert QualityConfig.from_yaml(os.path.join(root, "configs", "quality.yml")) == QualityConfig()


def test_config_validation():
    with pytest.raises(ValueError, match="not one of the references"):
        QualityConfig(novelty_against=["nope"])
    with pytest.raises(ValueError, match="needs `name`"):
        QualityConfig(arms=[{"name": "a"}])
    with pytest.raises(ValueError, match="duplicate"):
        QualityConfig(arms=[{"name": "drugs", "files": ["x"]}])
    with pytest.raises(ValueError, match="sample_size"):
        QualityConfig(sample_size=1)


def test_read_smiles_formats(tmp_path):
    assert read_smiles(write(tmp_path / "a.csv", ["id,SMILES,x", "1,CCO,3", "2,CCN,4"])) == ["CCO", "CCN"]
    assert read_smiles(write(tmp_path / "b.csv", ["name;smiles", "a;CCO"])) == ["CCO"]
    # the result file of a search: no header, elapsed first
    assert read_smiles(write(tmp_path / "c.csv", ["12.5 CCO 1.9 -6.1", "3.0 CCN 2.0 -5.0"])) == ["CCO", "CCN"]
    # a plain SMILES list with ids (DUD-E .ism)
    assert read_smiles(write(tmp_path / "d.ism", ["CCO 111 222", "CCN 333 444"])) == ["CCO", "CCN"]
    assert read_smiles(write(tmp_path / "e.txt", ["CCO", "CCN"])) == ["CCO", "CCN"]


def test_expand_missing_pattern_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        Q.expand([str(tmp_path / "nothing*.csv")])


def test_summarize_intervals():
    one = summarize([0.5])
    assert (one["runs"], one["interval"], cell(one)) == (1, "none", "0.50")
    two = summarize([0.4, 0.6])
    assert two["interval"] == "range" and cell(two) == "0.50 (0.40-0.60)"
    three = summarize([0.4, 0.5, 0.6])
    assert three["interval"] == "t95" and three["low"] < 0.5 < three["high"]
    assert math.isclose(three["high"] - 0.5, 4.303 * 0.1 / math.sqrt(3), rel_tol=1e-3)
    assert cell(summarize([float("nan")])) == "n/a"
    # shares stay inside [0, 1]; a constant metric prints bare
    bounded = summarize([0.96, 1.0, 1.0], upper=1.0)
    assert bounded["high"] == 1.0 and bounded["low"] >= 0.0
    assert summarize([0.0, 0.0, 0.01])["low"] == 0.0
    assert cell(summarize([1.0, 1.0, 1.0], upper=1.0)) == "1.00"
    assert Q.is_share("valid") and not Q.is_share("mean logP") and not Q.is_share("SA score")


def test_run_metrics_counts_invalid_and_duplicate_molecules(tmp_path):
    reference = Reference(config(tmp_path))
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1OC(C)=O", "C1CC", "CCCCCCCCCC", "CCO"]
    metrics, rows = run_metrics(smiles, reference)
    assert metrics["molecules"] == 5
    assert metrics["valid"] == pytest.approx(4 / 5)
    assert metrics["unique"] == pytest.approx(3 / 4)       # the two spellings of aspirin collapse
    assert len(rows) == 3
    assert metrics["known in drugs"] == pytest.approx(1 / 3)   # aspirin is in the reference set
    assert 0.0 <= metrics["QED"] <= 1.0
    assert metrics["SA score"] > 0
    assert metrics["acyclic"] == pytest.approx(2 / 3)
    assert metrics["mean heavy atoms"] == pytest.approx((13 + 10 + 3) / 3)
    assert metrics["unseen atom neighbourhood"] >= 0.0


def test_alerts_are_found(tmp_path):
    reference = Reference(config(tmp_path))
    # an aldehyde and a catechol-like PAINS-prone dye fragment versus alert-free ibuprofen
    flagged, rows = run_metrics(["CC=O", "O=C(C=Cc1ccccc1)C=Cc1ccccc1", "OC1=CC=C(O)C=C1"], reference)
    clean, _ = run_metrics(["CC(C)Cc1ccc(C(C)C(=O)O)cc1"], reference)
    assert flagged["PAINS or Brenk alert"] > clean["PAINS or Brenk alert"]
    assert any(row["brenk"] or row["pains"] for row in rows)
    assert Q.top_alerts(rows)["brenk"]


def test_a_reference_run_is_not_novel_against_itself(tmp_path):
    reference = Reference(config(tmp_path))
    metrics, _ = run_metrics(DRUGS, reference, member_of="drugs")
    assert math.isnan(metrics["nn similarity to drugs"])
    assert metrics["nn similarity to ar_ligands"] > 0.5      # the ligands are five of those drugs
    # without its own contribution every neighbourhood of a drug counts one less
    leave_one_out, _ = run_metrics(DRUGS, reference, member_of="drugs")
    plain, _ = run_metrics(DRUGS, reference)
    assert leave_one_out["unseen atom neighbourhood"] >= plain["unseen atom neighbourhood"]


def test_diversity_metrics(tmp_path):
    reference = Reference(config(tmp_path))
    same, _ = run_metrics(["CCCCCC", "CCCCCCC", "CCCCCCCC"], reference)
    varied, _ = run_metrics(["c1ccccc1O", "CCN(CC)CC", "C1CCNCC1C(=O)O"], reference)
    assert varied["internal diversity"] > same["internal diversity"]
    assert varied["scaffolds per molecule"] >= same["scaffolds per molecule"]
    assert same["clusters per molecule"] <= varied["clusters per molecule"]


def test_end_to_end(tmp_path):
    search = write(tmp_path / "l2_r1_nmcs.csv", [f"{i}.0 {s} 1.9 -6.0" for i, s in enumerate(DRUGS)])
    other = write(tmp_path / "l2_r2_nmcs.csv", [f"{i}.0 {s} 1.9 -6.0" for i, s in enumerate(reversed(DRUGS))])
    third = write(tmp_path / "l2_r3_nmcs.csv", [f"{i}.0 {s} 1.9 -6.0" for i, s in enumerate(DRUGS[::2] + ["CCO", "CCN"])])
    cfg = config(tmp_path, arms=[{"name": "nmcs", "files": [str(tmp_path / "l2_r*_nmcs.csv")]}])
    outcome = run(cfg)
    out = cfg.output_dir
    for name in ("report.md", "summary.json", "runs.csv", "molecules.csv"):
        assert os.path.exists(os.path.join(out, name))
    assert outcome["results"]["nmcs"]["runs"] == 3
    assert outcome["results"]["drugs"]["runs"] == 2
    assert outcome["results"]["nmcs"]["metrics"]["QED"]["interval"] == "t95"
    report = open(os.path.join(out, "report.md")).read()
    assert "| nmcs | 3 |" in report and "| drugs | 2 |" in report
    assert "no interval, no claim" in report
    with open(os.path.join(out, "runs.csv")) as f:
        assert {row["arm"] for row in csv.DictReader(f)} == {"drugs", "ar_ligands", "nmcs"}
    with open(os.path.join(out, "summary.json")) as f:
        assert "nmcs" in json.load(f)["arms"]
    with open(os.path.join(out, "molecules.csv")) as f:
        assert {"arm", "run", "smiles", "qed", "sa", "pains", "brenk"} <= set(csv.DictReader(f).fieldnames)
