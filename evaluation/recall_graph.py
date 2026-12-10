"""Recall of the graph generator on several molecule sets (added 2026-12-09): which share of the molecules of each set
can the generator build, with legal moves only?

    python -m evaluation.recall_graph [--config configs/recall_graph.yml]

Every set is first standardized exactly like the reference set the generator's whitelist is counted in
(`preprocessing.standardize.standardize_smiles`: largest fragment, neutralized, stereo / isotopes removed, Kekule form) and
restricted to the atoms of the search (`allowed_elements`, default C N O S F Cl; charges only in nitro / N-oxide groups); the
molecules removed by that restriction are counted per reason, they are not "missed" by the generator. The size filter of the
standardization is set high (`standardize_max_mol_weight`) so that the molecular weight is decided by the generator's own
bounds, which the variants change. `can_build` (`evaluation.reach_graph`) is the same exact constructive check as for
`evaluation.evaluate_graph`: a molecule counts as built when a sequence of legal moves of the real `GraphState` gives it
(verified by InChIKey).

Reading the numbers: the whitelist of atom environments / aromatic units is counted in the reference set `graph.reference`
(drugs, min_count 3). For that set itself the recall is therefore in-sample; for every other set it is out-of-sample, so it
also measures how well the drug-derived rules transfer. Writes `report.md`, `summary.json` and `recall.csv` into `output_dir`.
"""

import argparse
import csv
import dataclasses
import json
import logging
import multiprocessing
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from graphgame.config import GraphGameConfig
from settings.config import find_config, read_yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/recall_graph.yml"


def _default_datasets():
    return [
        {"name": "drugs (reference, in-sample)", "files": ["data/drugs/standardized.csv"]},
        {"name": "AR ligands (ChEMBL)", "files": ["data/rf/ar_ligands.csv"]},
        {"name": "HER2 ligands (ChEMBL)", "files": ["result/docking_audit/her2_enrichment/chembl_her2.csv"]},
        {"name": "DUD-E AR actives", "files": ["result/surrogates/dude/andr_actives_final.ism"]},
        {"name": "DUD-E AR decoys (ZINC)", "files": ["result/surrogates/dude/andr_decoys_final.ism"]},
        {"name": "DUD-E kinase decoys (ZINC)", "files": [f"result/docking_audit/her2_enrichment/{t}_decoys_final.ism"
                                                          for t in ("egfr", "vgfr2", "kit", "abl1", "src", "lck", "jak2", "met")]},
    ]


def _default_variants():
    return [
        {"name": "as configured", "graph": {}},
        {"name": "as configured, first atom carbon", "graph": {"first_atom": "carbon"}},
        {"name": "permissive (weight 100-1500, no ring caps)",
         "graph": {"min_mol_weight": 100.0, "max_mol_weight": 1500.0, "max_rings": None, "max_ring_system": None,
                   "min_ring_size": None, "max_ring_size": None}},
    ]


@dataclass
class RecallConfig:
    datasets: list = field(default_factory=_default_datasets)    # {name, files: [csv with a `smiles` column | .ism (smiles first)]}
    variants: list = field(default_factory=_default_variants)    # {name, graph: {GraphGameConfig keys}}
    graph: dict = field(default_factory=dict)                    # GraphGameConfig keys of the model (reference, min_count, cache_dir)
    allowed_elements: list = field(default_factory=lambda: ["C", "N", "O", "S", "F", "Cl"])
    standardize_max_mol_weight: float = 5000.0     # the generator's bounds decide the size, not the standardization
    sample: Optional[int] = 2000                   # molecules per set after the restriction (null = all)
    seed: int = 0
    workers: int = 3
    output_dir: str = "result/recall_graph"

    def __post_init__(self):
        for dataset in self.datasets:
            if "name" not in dataset or not dataset.get("files") or set(dataset) - {"name", "files", "sample"}:
                raise ValueError(f"a dataset needs `name` and `files` (and may have `sample`), got {dataset}")
        for variant in self.variants:
            if "name" not in variant or set(variant) - {"name", "graph"}:
                raise ValueError(f"a variant needs `name` and may have `graph`, got {variant}")
            GraphGameConfig.from_dict({**self.graph, **variant.get("graph", {})})
        if self.workers < 1:
            raise ValueError("workers must be >= 1")

    @classmethod
    def from_yaml(cls, name) -> "RecallConfig":
        data = read_yaml(find_config(name))
        unknown = sorted(set(data) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"unknown key(s) {unknown} in the recall config")
        return cls(**data)


def read_smiles(path):
    """SMILES of a CSV with a `smiles` column or of a DUD-E style `.ism` file (SMILES first, then an id)."""
    if path.endswith(".ism"):
        with open(path, encoding="utf-8") as handle:
            return [line.split()[0] for line in handle if line.strip()]
    with open(path, newline="", encoding="utf-8") as handle:
        return [row["smiles"] for row in csv.DictReader(handle)]


def load_dataset(dataset, config: RecallConfig):
    """(standardized unique molecules, {reason: removed}, number of rows read)."""
    from preprocessing.standardize import compile_charged_groups, standardize_smiles
    std = _standardize_config(config)
    patterns = compile_charged_groups(std)
    rows = [s for path in dataset["files"] for s in read_smiles(path)]
    kept, removed, seen = [], Counter(), set()
    for smiles in rows:
        result, reason = standardize_smiles(smiles, std, patterns)
        if result is None:
            removed[reason] += 1
            continue
        if result.key in seen:
            removed["duplicate"] += 1
            continue
        seen.add(result.key)
        kept.append(result)
    return kept, removed, len(rows)


def _standardize_config(config: RecallConfig):
    from preprocessing.standardize import StandardizeConfig
    return StandardizeConfig(allowed_elements=list(config.allowed_elements), max_mol_weight=config.standardize_max_mol_weight)


# --- worker side -------------------------------------------------------------------------------------------------------------

_STATE = {}


def _init_worker(graph, variants):
    from graphgame.runtime import load_model
    from graphgame.state import GraphState
    os.nice(5)                                     # leave the interactive / GPU work its CPU
    _STATE["model"] = load_model(GraphGameConfig.from_dict(graph))
    _STATE["variants"] = [GraphGameConfig.from_dict({**graph, **v.get("graph", {})}) for v in variants]
    _STATE["state_cls"] = GraphState
    _STATE["current"] = None


def _task(args):
    from evaluation.reach_graph import can_build
    variant, smiles = args
    if _STATE["current"] != variant:
        _STATE["state_cls"].configure(_STATE["model"], _STATE["variants"][variant])
        _STATE["current"] = variant
    started = time.time()
    try:
        ok, why = can_build(smiles)
    except Exception as error:                      # a molecule the checker cannot handle is reported, not fatal
        ok, why = False, f"checker error: {type(error).__name__}"
    return variant, smiles, bool(ok), why, round(time.time() - started, 2)


def run(config: RecallConfig) -> dict:
    rng = random.Random(config.seed)
    sets = {}
    for dataset in config.datasets:
        kept, removed, rows = load_dataset(dataset, config)
        limit = dataset.get("sample", config.sample)
        chosen = kept if limit is None or len(kept) <= limit else rng.sample(kept, limit)
        sets[dataset["name"]] = {"rows": rows, "removed": removed, "eligible": len(kept), "chosen": chosen}
        logger.info("%s: %d rows, %d eligible, %d tested", dataset["name"], rows, len(kept), len(chosen))
    tasks = [(v, m.smiles) for v in range(len(config.variants)) for d in sets.values() for m in d["chosen"]]
    lookup = {(name, m.smiles): m for name, d in sets.items() for m in d["chosen"]}
    owners = {}
    for name, d in sets.items():
        for m in d["chosen"]:
            owners.setdefault(m.smiles, []).append(name)
    started = time.time()
    results = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(config.workers, initializer=_init_worker, initargs=(config.graph, config.variants)) as pool:
        for i, item in enumerate(pool.imap_unordered(_task, tasks, chunksize=4), 1):
            results.append(item)
            if i % 200 == 0:
                logger.info("%d / %d molecules checked (%.0f s)", i, len(tasks), time.time() - started)
    os.makedirs(config.output_dir, exist_ok=True)
    outcome = {(v, s): (ok, why) for v, s, ok, why, _ in results}
    summary = {"elapsed_seconds": round(time.time() - started), "sets": {}}
    rows_out = []
    for name, d in sets.items():
        entry = {"rows": d["rows"], "removed": dict(d["removed"]), "eligible": d["eligible"], "tested": len(d["chosen"]), "variants": {}}
        heavy = [m.mol_weight for m in d["chosen"]]
        entry["weight_over_800"] = sum(w > 800 for w in heavy) / len(heavy) if heavy else 0.0
        for v, variant in enumerate(config.variants):
            built, reasons = 0, Counter()
            for m in d["chosen"]:
                ok, why = outcome[(v, m.smiles)]
                built += ok
                if not ok:
                    reasons[why] += 1
                rows_out.append({"set": name, "variant": variant["name"], "smiles": m.smiles, "weight": m.mol_weight, "built": int(ok), "reason": why})
            entry["variants"][variant["name"]] = {"built": built / len(d["chosen"]) if d["chosen"] else None, "n": len(d["chosen"]),
                                                   "reasons": reasons.most_common()}
        summary["sets"][name] = entry
    with open(os.path.join(config.output_dir, "recall.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["set", "variant", "smiles", "weight", "built", "reason"])
        writer.writeheader()
        writer.writerows(rows_out)
    with open(os.path.join(config.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    report = format_report(config, summary)
    with open(os.path.join(config.output_dir, "report.md"), "w") as handle:
        handle.write(report)
    print(report)
    return summary


def format_report(config: RecallConfig, summary: dict) -> str:
    from evaluation.evaluate_graph import _group
    names = [v["name"] for v in config.variants]
    lines = ["# Graph generator: recall on several molecule sets", "",
             f"Atoms allowed: {', '.join(config.allowed_elements)}; charges only in nitro / N-oxide groups; stereo removed. "
             f"Up to {config.sample} molecules per set (seed {config.seed}); 'built' = a sequence of legal moves of the real "
             "generator gives the molecule. The whitelist is counted in the reference set "
             f"`{config.graph.get('reference', GraphGameConfig().reference)}` (min_count {config.graph.get('min_count', 3)}): "
             "in-sample for that set, out-of-sample for the others.", "",
             "| set | rows | in scope | tested | " + " | ".join(names) + " | > 800 Da |", "|---|---|---|---|" + "---|" * len(names) + "---|"]
    for name, d in summary["sets"].items():
        cells = " | ".join(f"{100 * d['variants'][n]['built']:.1f}%" if d["variants"][n]["built"] is not None else "-" for n in names)
        lines.append(f"| {name} | {d['rows']} | {d['eligible']} ({100 * d['eligible'] / max(d['rows'], 1):.0f}%) | {d['tested']} | {cells} | "
                     f"{100 * d['weight_over_800']:.1f}% |")
    lines += ["", "'in scope' = molecules left after the restriction to the allowed atoms / charges and removal of duplicates; "
              "'> 800 Da' = share of the tested molecules heavier than the default maximum weight.", "", "## Removed by the restriction", ""]
    for name, d in summary["sets"].items():
        removed = ", ".join(f"{reason} {count}" for reason, count in sorted(d["removed"].items(), key=lambda kv: -kv[1])) or "none"
        lines.append(f"- {name}: {removed}")
    for n in names:
        lines += ["", f"## Why molecules are not built: {n}", ""]
        for name, d in summary["sets"].items():
            grouped = Counter()
            for reason, count in d["variants"][n]["reasons"]:
                grouped[_group(reason)] += count
            if grouped:
                lines += [f"**{name}** ({d['tested']} tested)", "", "| reason | molecules |", "|---|---|"]
                lines += [f"| {r} | {c} ({100 * c / d['tested']:.1f}%) |" for r, c in grouped.most_common(8)]
                lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML file (default %(default)s)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(RecallConfig.from_yaml(args.config))


if __name__ == "__main__":
    main()
