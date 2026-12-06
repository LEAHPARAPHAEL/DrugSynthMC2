"""Reachability of the reference molecules for the graph generator (graphgame), for several variants of its rules.

    python -m evaluation.evaluate_graph [--config configs/evaluate_graph.yml]

The same sample of the reference set is built under each variant, so the difference between two rows is what one
rule costs. Writes `report.md` and `reachability.csv` into `output_dir`.
"""

import argparse
import csv
import dataclasses
import json
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from graphgame.config import GraphGameConfig
from graphgame.model import Model
from graphgame.state import GraphState
from settings.config import find_config, read_yaml
from evaluation.distribution import sample
from evaluation.reach_graph import can_build

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/evaluate_graph.yml"


def _default_variants():
    return [
        {"name": "as configured", "graph": {}},
        {"name": "min weight 100", "graph": {"min_mol_weight": 100.0}},
        {"name": "min weight 100, no ring caps", "graph": {"min_mol_weight": 100.0, "max_rings": None, "max_ring_system": None,
                                                              "min_ring_size": None, "max_ring_size": None}},
    ]


@dataclass
class GraphEvalConfig:
    reference: str = "data/drugs/standardized.csv"      # from `python -m preprocessing.standardize`
    min_count: int = 3                                   # patterns seen in fewer molecules are not allowed
    output_dir: str = "result/evaluation_graph"
    seed: int = 0
    sample: Optional[int] = 800                          # reference molecules built per variant (null = all)
    variants: list = field(default_factory=_default_variants)

    def __post_init__(self):
        for variant in self.variants:
            if "name" not in variant or set(variant) - {"name", "graph"}:
                raise ValueError(f"a variant needs `name` and may have `graph`, got {variant}")
            GraphGameConfig.from_dict(variant.get("graph"))          # validates the keys
        if self.min_count < 1:
            raise ValueError("min_count must be >= 1")

    @classmethod
    def from_yaml(cls, name) -> "GraphEvalConfig":
        data = read_yaml(find_config(name))
        unknown = sorted(set(data) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"unknown key(s) {unknown} in the graph evaluation config")
        return cls(**data)


def run(config: GraphEvalConfig) -> dict:
    with open(config.reference, newline="", encoding="utf-8") as handle:
        reference = [row["smiles"] for row in csv.DictReader(handle)]
    model = Model.fit(reference, config.min_count)
    smiles = sample(reference, config.sample, config.seed)
    os.makedirs(config.output_dir, exist_ok=True)
    summary = {"reference_size": len(reference), "sample": len(smiles), "variants": {}}
    rows = []
    for variant in config.variants:
        GraphState.configure(model, GraphGameConfig.from_dict(variant.get("graph")))
        started = time.time()
        reasons, built = Counter(), 0
        for s in smiles:
            ok, why = can_build(s)
            built += ok
            if not ok:
                reasons[why] += 1
            rows.append({"variant": variant["name"], "smiles": s, "built": int(ok), "reason": why})
        summary["variants"][variant["name"]] = {"built": built / len(smiles), "reasons": reasons.most_common(),
                                                "seconds": round(time.time() - started, 1)}
        logger.info("%s: built %.1f%% (%d reasons)", variant["name"], 100 * built / len(smiles), len(reasons))
    with open(os.path.join(config.output_dir, "reachability.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variant", "smiles", "built", "reason"])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(config.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    report = format_report(config, model, summary)
    with open(os.path.join(config.output_dir, "report.md"), "w") as handle:
        handle.write(report)
    print(report)
    return summary


def _group(reason: str) -> str:
    """Group the environment reasons of the report under one line each kind."""
    for start in ("atom environment not in the whitelist", "hydrogen count differs from the whitelist's"):
        if reason.startswith(start):
            return start + " (rare atom neighbourhood: fewer than min_count molecules)"
    if reason.startswith("no aromatic unit of the catalogue"):
        return "aromatic ring that is not in the unit catalogue (fewer than min_count molecules)"
    if "fused ring tail" in reason and "fewer than min_count" in reason:
        return "fused aromatic ring tail not in the catalogue (fewer than min_count molecules)"
    return reason


def format_report(config, model, summary) -> str:
    lines = ["# Graph generator: reachability of reference molecules", "",
             f"Reference `{config.reference}` ({summary['reference_size']} molecules), sample {summary['sample']}, "
             f"seed {config.seed}, min_count {config.min_count}. 'built' = the real generator reproduces the molecule "
             "(checked by InChIKey) with legal moves only. Caps of the data: "
             f"{model.default_caps}.", "",
             "| variant | built | seconds |", "|---|---|---|"]
    for name, data in summary["variants"].items():
        lines.append(f"| {name} | {100 * data['built']:.1f}% | {data['seconds']} |")
    for name, data in summary["variants"].items():
        grouped = Counter()
        for reason, count in data["reasons"]:
            grouped[_group(reason)] += count
        lines += ["", f"## Why molecules are not built: {name}", "", "| reason | molecules |", "|---|---|"]
        lines += [f"| {reason} | {count} ({100 * count / summary['sample']:.1f}%) |" for reason, count in grouped.most_common()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML file (default %(default)s)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(GraphEvalConfig.from_yaml(args.config))


if __name__ == "__main__":
    main()
