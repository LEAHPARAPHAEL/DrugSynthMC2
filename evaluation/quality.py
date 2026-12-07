"""Tier 0 of the molecule-quality benchmark: what can be said about generated molecules WITHOUT running an oracle?

    python -m evaluation.quality --config configs/quality.yml

Input: any number of "arms" (a search configuration, a baseline, ...), each a list of files with one run per file; a file is a
`result/<job>.csv` of a search (`elapsed smiles lipinski docking`, no header), a CSV with a `smiles` column, or a plain list
of SMILES (an `.ism` file). The reference sets (drugs, known androgen-receptor ligands) are evaluated by the same code as
random draws of the same size, so every number has a yardstick next to it.

What is measured, per run (all molecules RDKit-parsed, then deduplicated):
  validity, uniqueness; novelty (nearest-neighbour Tanimoto and exact matches to each reference set); diversity (internal
  Tanimoto distance, Murcko scaffolds and Butina clusters per molecule); QED; PAINS and Brenk structural alerts; RDKit SA
  score; Lipinski and Veber rules; size and property means; the Kolmogorov-Smirnov distance of the main descriptors to the
  drug set and the share of molecules with an atom neighbourhood the drugs almost never show (evaluation.distribution).

The distance to the drug distribution is a DIAGNOSTIC, not a target (the aim is de novo molecules, not copies of drugs); the
numbers that matter are the alerts, the SA score, the novelty and the diversity. Sample size is fixed per run (`sample_size`):
scaffold and cluster counts depend on it, so arms are only comparable at the same size.

Statistics: one value per run; an arm with >= 3 runs shows mean and a 95 % t-interval over the runs, with 2 runs mean and
range, with 1 run the bare value (no interval, no claim). Files written to `output_dir`: report.md, summary.json,
runs.csv (arm, run, metric, value), molecules.csv (one row per unique valid molecule with its own properties, for later tiers).
"""

import argparse
import csv
import dataclasses
import glob
import json
import logging
import math
import os
import random
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import QED
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold

from evaluation import distribution as D
from settings.config import find_config, read_yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/quality.yml"

# Descriptors whose mean and distance to the drug distribution are reported.
HEADLINE = ["heavy atoms", "molecular weight", "logP", "polar surface area", "H-bond donors", "H-bond acceptors",
            "rotatable bonds", "rings", "aromatic rings", "fraction sp3 carbon"]

# 95 % two-sided Student t critical values by degrees of freedom (1.96 beyond the table).
T_CRITICAL = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
              12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


@dataclass
class QualityConfig:
    output_dir: str = "result/quality"
    seed: int = 0
    sample_size: int = 100                      # molecules per run (a longer file is sampled, a shorter one used whole)
    reference_runs: int = 5                     # random draws of `sample_size` molecules per reference set
    references: dict = field(default_factory=lambda: {"drugs": "data/drugs/standardized.csv",
                                                       "ar_ligands": "data/rf/ar_ligands.csv"})
    novelty_against: list = field(default_factory=lambda: ["drugs", "ar_ligands"])   # names of `references`
    novelty_similarity: float = 0.4             # a molecule is "novel" w.r.t. a set below this nearest-neighbour Tanimoto
    distribution_reference: str = "drugs"       # the set of the KS distances and of the atom-neighbourhood check
    distribution_sample: int = 3000             # molecules of it used for the KS distances
    environment_min_count: int = 3              # an atom neighbourhood is "seen" if this many reference molecules have it
    cluster_distance: float = 0.6               # Butina cut-off (1 - Tanimoto) of the cluster count
    sa_max: float = 4.5                         # SA score up to which a molecule counts as easy to make
    arms: list = field(default_factory=list)    # [{name: str, files: [path or glob, ...]}], one run per file

    def __post_init__(self):
        if self.sample_size < 2 or self.reference_runs < 1 or self.environment_min_count < 1:
            raise ValueError("sample_size must be >= 2, reference_runs and environment_min_count >= 1")
        for name in [self.distribution_reference, *self.novelty_against]:
            if name not in self.references:
                raise ValueError(f"`{name}` is not one of the references {sorted(self.references)}")
        seen = set(self.references)
        for arm in self.arms:
            unknown = sorted(set(arm) - {"name", "files"})
            if unknown or "name" not in arm or not arm.get("files"):
                raise ValueError(f"an arm needs `name` and a non-empty `files` list (and nothing else), got {arm}")
            if arm["name"] in seen:
                raise ValueError(f"duplicate arm / reference name `{arm['name']}`")
            seen.add(arm["name"])

    @classmethod
    def from_yaml(cls, name) -> "QualityConfig":
        data = read_yaml(find_config(name))
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown key(s) {unknown} in the quality config (valid: {sorted(known)})")
        return cls(**data)


# ---------------------------------------------------------------- reading molecules

def read_smiles(path: str) -> list:
    """The SMILES of a file: a table with a `smiles` column (header; `,` `;` tab or blanks), or a headerless file whose
    first field is a SMILES, or its second when the first is a number (the `result/<job>.csv` of a search)."""
    with open(path, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if not lines:
        return []
    first = lines[0]
    delimiter = next((d for d in ",;\t" if d in first), None)
    fields = first.split(delimiter) if delimiter else first.split()
    header = [h.strip().strip('"').lower() for h in fields]
    column = next((i for i, h in enumerate(header) if h == "smiles"), None)
    if column is None:
        column = next((i for i, h in enumerate(header) if "smiles" in h), None)
    if column is not None:
        rows = csv.reader(lines[1:], delimiter=delimiter or " ", skipinitialspace=True) if delimiter else (l.split() for l in lines[1:])
        return [row[column].strip() for row in rows if len(row) > column and row[column].strip()]
    try:
        float(fields[0])
        column = 1
    except ValueError:
        column = 0
    return [line.split(delimiter)[column].strip() for line in lines if len(line.split(delimiter)) > column]


def expand(patterns: list) -> list:
    """Files named by paths or globs, in a stable order; a pattern that matches nothing is an error."""
    found = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"no file matches `{pattern}`")
        found.extend(matches)
    return found


def draw(items: list, count: int, label: str, seed: int) -> list:
    """`count` items without replacement (all when fewer), reproducible per (seed, label)."""
    if len(items) <= count:
        return list(items)
    return random.Random(f"{seed}:{label}").sample(items, count)


# ---------------------------------------------------------------- per-molecule and per-run metrics

def _catalog(kind: str) -> FilterCatalog:
    params = FilterCatalogParams()
    params.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, kind))
    return FilterCatalog(params)


def _sa_function():
    from scoring.sa import _module

    return _module().calculateScore


def inchikey14(mol) -> str:
    return Chem.MolToInchiKey(mol).split("-")[0]


def murcko(mol) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return ""


def butina_clusters(fps: list, distance: float) -> int:
    """Number of Butina clusters of the fingerprints at the 1 - Tanimoto cut-off `distance`."""
    from rdkit.ML.Cluster import Butina

    if len(fps) < 2:
        return len(fps)
    dists = []
    for i in range(1, len(fps)):
        dists.extend(1.0 - np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    return len(Butina.ClusterData(dists, len(fps), distance, isDistData=True))


def internal_diversity(fps: list) -> float:
    """1 - mean pairwise Tanimoto similarity."""
    if len(fps) < 2:
        return float("nan")
    total, pairs = 0.0, 0
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        total += sum(sims)
        pairs += len(sims)
    return 1.0 - total / pairs


class Reference:
    """What the metrics compare against, built once from the reference files."""

    def __init__(self, config: QualityConfig):
        self.config = config
        self.molecules = {}
        for name, path in config.references.items():
            parsed = [m for m in (D.parse(s) for s in read_smiles(path)) if m is not None]
            if not parsed:
                raise ValueError(f"reference `{name}` ({path}) has no valid molecule")
            self.molecules[name] = parsed
        self.fingerprints = {name: D.fingerprints(self.molecules[name]) for name in config.novelty_against}
        self.keys = {name: {inchikey14(m) for m in self.molecules[name]} for name in config.novelty_against}
        distribution = self.molecules[config.distribution_reference]
        self.environment_counts = D.environment_counts(distribution)
        sampled = D.sample(distribution, config.distribution_sample, config.seed)
        described = [D.descriptors(m) for m in sampled]
        self.descriptors = {name: np.array([d[name] for d in described]) for name in HEADLINE}
        self.pains, self.brenk = _catalog("PAINS"), _catalog("BRENK")
        self.sa = _sa_function()


def molecule_properties(mol, reference: Reference) -> dict:
    """Everything that is a property of one molecule (the run metrics are averages and shares of these)."""
    config = reference.config
    values = D.descriptors(mol)
    pains = [e.GetDescription() for e in reference.pains.GetMatches(mol)]
    brenk = [e.GetDescription() for e in reference.brenk.GetMatches(mol)]
    values.update({
        "qed": QED.qed(mol),
        "sa": float(reference.sa(mol)),
        "pains": pains,
        "brenk": brenk,
        "ro5": values["molecular weight"] <= 500 and values["logP"] <= 5 and values["H-bond donors"] <= 5
        and values["H-bond acceptors"] <= 10,
        "veber": values["polar surface area"] <= 140 and values["rotatable bonds"] <= 10,
    })
    return values


def run_metrics(smiles: list, reference: Reference, member_of: Optional[str] = None) -> tuple:
    """(metrics of one run, per-molecule rows). `member_of` names the reference set the run was drawn from: its novelty
    against itself is undefined and its atom neighbourhoods are counted without the molecule's own contribution."""
    config = reference.config
    parsed = [(s, D.parse(s)) for s in smiles]
    valid = [(s, m) for s, m in parsed if m is not None]
    unique, seen = [], set()
    for s, m in valid:
        canonical = Chem.MolToSmiles(m)
        if canonical not in seen:
            seen.add(canonical)
            unique.append((canonical, m))
    nan = float("nan")
    metrics = {"molecules": float(len(smiles)), "valid": len(valid) / max(len(smiles), 1),
               "unique": len(unique) / max(len(valid), 1)}
    if not unique:
        return metrics, []

    mols = [m for _, m in unique]
    props = [molecule_properties(m, reference) for m in mols]
    fps = D.fingerprints(mols)
    rows = [{"smiles": s, **{"qed": p["qed"], "sa": p["sa"], "pains": ";".join(p["pains"]),
                             "brenk": ";".join(p["brenk"]), "heavy atoms": p["heavy atoms"]}}
            for (s, _), p in zip(unique, props)]

    for name in config.novelty_against:
        if name == member_of:
            metrics[f"nn similarity to {name}"] = metrics[f"novel vs {name}"] = metrics[f"known in {name}"] = nan
            continue
        similarity = D.nearest_similarity(fps, reference.fingerprints[name])
        metrics[f"nn similarity to {name}"] = float(similarity.mean())
        metrics[f"novel vs {name}"] = float((similarity < config.novelty_similarity).mean())
        known = [inchikey14(m) in reference.keys[name] for m in mols]
        metrics[f"known in {name}"] = float(np.mean(known))
        for row, s, k in zip(rows, similarity, known):
            row[f"nn similarity to {name}"] = float(s)
            row[f"known in {name}"] = int(k)

    scaffolds = {murcko(m) for m in mols}
    metrics["internal diversity"] = internal_diversity(fps)
    metrics["scaffolds per molecule"] = len(scaffolds) / len(mols)
    metrics["clusters per molecule"] = butina_clusters(fps, config.cluster_distance) / len(mols)
    metrics["acyclic"] = float(np.mean([p["rings"] == 0 for p in props]))

    metrics["QED"] = float(np.mean([p["qed"] for p in props]))
    metrics["PAINS alert"] = float(np.mean([bool(p["pains"]) for p in props]))
    metrics["Brenk alert"] = float(np.mean([bool(p["brenk"]) for p in props]))
    metrics["PAINS or Brenk alert"] = float(np.mean([bool(p["pains"] or p["brenk"]) for p in props]))
    metrics["SA score"] = float(np.mean([p["sa"] for p in props]))
    metrics[f"SA score <= {config.sa_max:g}"] = float(np.mean([p["sa"] <= config.sa_max for p in props]))
    metrics["Lipinski rule of five"] = float(np.mean([p["ro5"] for p in props]))
    metrics["Veber rules"] = float(np.mean([p["veber"] for p in props]))

    for name in HEADLINE:
        column = np.array([p[name] for p in props], dtype=float)
        metrics[f"mean {name}"] = float(column.mean())
        metrics[f"KS {name}"] = D.ks_distance(reference.descriptors[name], column)
    metrics["mean KS"] = float(np.mean([metrics[f"KS {name}"] for name in HEADLINE]))
    for group in D.GROUPS:
        metrics[f"group: {group}"] = float(np.mean([p[f"group: {group}"] for p in props]))

    offset = 1 if member_of == config.distribution_reference else 0
    flagged = sum(any(reference.environment_counts.get(e, 0) - offset < config.environment_min_count
                      for e in D.environments(m)) for m in mols)
    metrics["unseen atom neighbourhood"] = flagged / len(mols)
    for row, p in zip(rows, props):
        row["ro5"], row["veber"] = int(p["ro5"]), int(p["veber"])
    return metrics, rows


def top_alerts(rows: list, limit: int = 8) -> dict:
    """The most frequent PAINS / Brenk alert names over molecule rows."""
    counts = {"pains": {}, "brenk": {}}
    for row in rows:
        for kind in counts:
            for name in filter(None, row[kind].split(";")):
                counts[kind][name] = counts[kind].get(name, 0) + 1
    return {kind: sorted(found.items(), key=lambda kv: -kv[1])[:limit] for kind, found in counts.items()}


# ---------------------------------------------------------------- aggregation over runs

def summarize(values: list, upper: Optional[float] = None) -> dict:
    """Mean over the runs with a 95 % t-interval (>= 3 runs), the range (2 runs) or nothing (1 run). Every metric is
    non-negative; `upper` (1.0 for shares) bounds the interval too."""
    finite = [v for v in values if v is not None and not math.isnan(v)]
    if not finite:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "runs": 0, "interval": "none"}
    mean = float(np.mean(finite))
    if len(finite) >= 3:
        df = len(finite) - 1
        t = T_CRITICAL[max(k for k in T_CRITICAL if k <= df)] if df <= 30 else 1.96   # the next smaller entry: conservative
        half = t * float(np.std(finite, ddof=1)) / math.sqrt(len(finite))
        low, high = max(mean - half, 0.0), mean + half
        return {"mean": mean, "low": low, "high": high if upper is None else min(high, upper), "runs": len(finite),
                "interval": "t95"}
    if len(finite) == 2:
        return {"mean": mean, "low": min(finite), "high": max(finite), "runs": 2, "interval": "range"}
    return {"mean": mean, "low": mean, "high": mean, "runs": 1, "interval": "none"}


def is_share(key: str) -> bool:
    """True for the metrics bounded by 1 (shares, similarities, distances); False for counts and raw property means."""
    return not (key == "molecules" or key == "SA score" or (key.startswith("mean ") and key != "mean KS"))


def cell(summary: dict, digits: int = 2) -> str:
    if summary["runs"] == 0 or math.isnan(summary["mean"]):
        return "n/a"
    text = f"{summary['mean']:.{digits}f}"
    if f"{summary['low']:.{digits}f}" == f"{summary['high']:.{digits}f}" == text:
        return text                                      # no spread at this precision
    if summary["interval"] == "t95":
        return f"{text} [{summary['low']:.{digits}f}, {summary['high']:.{digits}f}]"
    if summary["interval"] == "range":
        return f"{text} ({summary['low']:.{digits}f}-{summary['high']:.{digits}f})"
    return text


def table_groups(config: QualityConfig) -> list:
    """(title, [(metric, column label, digits)]) of the report."""
    novelty = []
    for name in config.novelty_against:
        novelty += [(f"nn similarity to {name}", f"nn sim. {name}", 2), (f"novel vs {name}", f"novel vs {name}", 2),
                    (f"known in {name}", f"known in {name}", 3)]
    return [
        ("Validity, uniqueness, novelty", [("molecules", "molecules", 0), ("valid", "valid", 3), ("unique", "unique", 3)] + novelty),
        ("Diversity", [("internal diversity", "internal diversity", 2), ("scaffolds per molecule", "scaffolds / molecule", 2),
                       ("clusters per molecule", "clusters / molecule", 2), ("acyclic", "acyclic", 2)]),
        ("Drug-likeness, alerts, synthesizability", [
            ("QED", "QED", 2), ("PAINS alert", "PAINS", 2), ("Brenk alert", "Brenk", 2), ("PAINS or Brenk alert", "any alert", 2),
            ("SA score", "SA score", 2), (f"SA score <= {config.sa_max:g}", f"SA <= {config.sa_max:g}", 2),
            ("Lipinski rule of five", "Lipinski", 2), ("Veber rules", "Veber", 2)]),
        ("Size and properties (means)", [(f"mean {name}", name, 1) for name in HEADLINE]),
        ("Distance to the " + config.distribution_reference + " distribution (diagnostic, not a target)",
         [("mean KS", "mean KS", 2)] + [(f"KS {name}", name, 2) for name in HEADLINE]
         + [("unseen atom neighbourhood", "unseen atom neighbourhood", 2)]),
    ]


def format_report(config: QualityConfig, results: dict, alerts: dict) -> str:
    lines = ["# Molecule quality, Tier 0 (no oracle)", "",
             f"{config.sample_size} molecules per run (seed {config.seed}); references: "
             + ", ".join(f"{k} = {v}" for k, v in config.references.items()) + ".", "",
             "Cells are the mean over runs with a 95 % t-interval in brackets (3+ runs), the range in parentheses (2 runs) or the "
             "bare value (1 run: no interval, no claim). Rows named after a reference set are random draws of the same size "
             f"from that set ({config.reference_runs} draws): they are the yardstick, not competitors. "
             "Higher is better only for QED, internal diversity, scaffolds, clusters and novelty; "
             "alerts and SA score: lower is better; KS distances are diagnostics.", ""]
    names = list(results)
    for title, columns in table_groups(config):
        lines += [f"## {title}", "", "| arm | runs | " + " | ".join(label for _, label, _ in columns) + " |",
                  "|---|---|" + "---|" * len(columns)]
        for name in names:
            cells = [cell(results[name]["metrics"].get(key, summarize([])), digits) for key, _, digits in columns]
            lines.append(f"| {name} | {results[name]['runs']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Most frequent structural alerts (all runs of an arm pooled)", ""]
    for name in names:
        found = alerts.get(name, {})
        text = "; ".join(f"{kind} {', '.join(f'{a} ({n})' for a, n in items) or 'none'}" for kind, items in found.items())
        lines.append(f"- **{name}**: {text}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- driver

def run(config: QualityConfig) -> dict:
    os.makedirs(config.output_dir, exist_ok=True)
    reference = Reference(config)
    runs = {}      # arm -> list of (run label, smiles list, member_of)
    for name, path in config.references.items():
        pool = [Chem.MolToSmiles(m) for m in reference.molecules[name]]
        runs[name] = [(f"draw{i}", draw(pool, config.sample_size, f"{name}:{i}", config.seed), name)
                      for i in range(config.reference_runs)]
    for arm in config.arms:
        entries = []
        for path in expand(arm["files"]):
            smiles = read_smiles(path)
            if len(smiles) < config.sample_size:
                logger.warning("%s has %d molecules, fewer than sample_size %d", path, len(smiles), config.sample_size)
            entries.append((os.path.basename(path), draw(smiles, config.sample_size, f"{arm['name']}:{path}", config.seed), None))
        runs[arm["name"]] = entries

    results, alerts, run_rows, molecule_rows = {}, {}, [], []
    for name, entries in runs.items():
        per_run, pooled = [], []
        for label, smiles, member_of in entries:
            metrics, rows = run_metrics(smiles, reference, member_of)
            per_run.append(metrics)
            pooled += rows
            run_rows += [(name, label, key, value) for key, value in metrics.items()]
            molecule_rows += [{"arm": name, "run": label, **row} for row in rows]
            logger.info("%s / %s: %d molecules", name, label, len(smiles))
        keys = list(dict.fromkeys(k for m in per_run for k in m))
        results[name] = {"runs": len(per_run),
                         "metrics": {k: summarize([m.get(k, float("nan")) for m in per_run], 1.0 if is_share(k) else None)
                                 for k in keys}}
        alerts[name] = top_alerts(pooled)

    with open(os.path.join(config.output_dir, "runs.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "run", "metric", "value"])
        writer.writerows(run_rows)
    columns = list(dict.fromkeys(k for row in molecule_rows for k in row))
    with open(os.path.join(config.output_dir, "molecules.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(molecule_rows)
    report = format_report(config, results, alerts)
    with open(os.path.join(config.output_dir, "report.md"), "w") as f:
        f.write(report)
    with open(os.path.join(config.output_dir, "summary.json"), "w") as f:
        json.dump({"config": dataclasses.asdict(config), "arms": results, "alerts": alerts}, f, indent=2, default=str)
    return {"results": results, "alerts": alerts, "report": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tier 0 molecule-quality benchmark (see configs/quality.yml for every key).")
    parser.add_argument("--config", default=None, metavar="FILE",
                        help="YAML config file (a path, or a file name of configs/); default: the built-in defaults")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = QualityConfig.from_yaml(args.config) if args.config else QualityConfig()
    outcome = run(config)
    logger.info("report written to %s", os.path.join(config.output_dir, "report.md"))
    print(outcome["report"])
    return outcome


if __name__ == "__main__":
    main()
