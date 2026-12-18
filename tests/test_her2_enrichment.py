"""evaluation.docking_audit.enrichment.compare on synthetic labels: a perfect oracle, a size-only oracle, and the report files."""

import argparse
import csv
import json
import random

from evaluation.docking_audit import enrichment as E


def write(tmp_path, affinity):
    rng = random.Random(0)
    rows, labels = [], []
    for i in range(90):
        source = ("active", "weak", "decoy")[i % 3]
        size = rng.randint(25, 45)
        smiles = f"C{i}"
        rows.append({"smiles": smiles, "source": source, "id": "", "pchembl": 8.0 if source == "active" else (4.5 if source == "weak" else ""),
                     "heavy_atoms": size, "mol_weight": size * 13.0, "logp": rng.uniform(1, 5)})
        labels.append({"smiles": smiles, "raw": affinity(source, size), "seconds": 1})
    for name, data in (("molecules.csv", rows), ("labels_vina_her2.csv", labels)):
        with open(tmp_path / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def summary(tmp_path):
    E.compare(argparse.Namespace(dir=str(tmp_path)))
    return json.load(open(tmp_path / "summary.json"))


def test_perfect_oracle_has_auroc_one(tmp_path):
    write(tmp_path, lambda source, size: -11.0 if source == "active" else -8.0)
    result = summary(tmp_path)
    assert result["Vina (-affinity) | active vs decoy"]["auroc"][0] == 1.0
    assert (tmp_path / "report.md").exists()


def test_size_only_oracle_is_chance_inside_size_bands_and_after_size_removal(tmp_path):
    write(tmp_path, lambda source, size: -0.3 * size)          # bigger = better, whatever the class
    result = summary(tmp_path)
    assert abs(result["vina size removed"]["auroc"][0] - 0.5) < 0.2
    assert abs(result["Vina (-affinity) | active vs decoy"]["auroc"][0] - 0.5) < 0.2


def test_boltz_comparison_separates_a_perfect_predictor_and_removes_size(tmp_path):
    write(tmp_path, lambda source, size: -9.0)
    boltz = tmp_path / "boltz"
    boltz.mkdir()
    meta = list(csv.DictReader(open(tmp_path / "molecules.csv")))
    rng = random.Random(1)
    with open(boltz / "pred_boltz2.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["smiles", "value", "pic50", "probability"])
        writer.writeheader()
        for m in meta:
            good = m["source"] == "active"
            writer.writerow({"smiles": m["smiles"], "value": -1.0 if good else 1.0, "pic50": 7.0 if good else 5.0,
                             "probability": 0.9 if good else 0.1 + 0.01 * rng.random()})
    E.compare_boltz(argparse.Namespace(dir=str(tmp_path), boltz=str(boltz)))
    result = json.load(open(boltz / "summary.json"))
    assert result["Boltz-2 binder probability"]["auroc"][0] == 1.0
    assert result["Boltz-2 predicted pIC50 size removed"]["auroc"][0] > 0.9
    assert (boltz / "report.md").exists()
