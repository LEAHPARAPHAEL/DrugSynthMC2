"""Evaluate the molecule generator against a reference set of drugs.

    python -m evaluation.evaluate_generator [--config configs/evaluate.yml]

Two questions, both answered with numbers, for the generator configured by `generator_config`:

1. REACHABILITY: can the rules build the reference molecules? (`evaluation.reach`: a search on the real game,
   n-gram pruning off.) Run once for the rules as configured and once for each variant of the `game` settings,
   so the gap between two variants says what one restriction costs (token budget, open rings, ring sizes).
2. DISTRIBUTION AND NOVELTY: do playouts of the generator (n-gram pruning on, as in a search) look like the
   reference (size, rings, polarity, functional groups), contain neighbourhoods no drug has, and stay away from
   copying the reference? (`evaluation.distribution`)

Writes `report.md`, `summary.json`, `reachability.csv` and one `generated_*.csv` per heuristic weight into
`output_dir`. The reference file comes from `python -m preprocessing.standardize`.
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

import numpy as np

from settings.config import Config, activate, cpu_count, find_config, read_yaml
from game import smiles_gen as G
from search.base import playout
from evaluation import distribution as D
from evaluation.reach import Reach, can_build

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/evaluate.yml"


def _default_variants():
    return [
        {"name": "rules as configured", "game": {}},
        {"name": "+ token budget 200", "game": {"max_tokens": 200}},
        {"name": "+ 4 open rings", "game": {"max_tokens": 200, "max_open_rings": 4}},
        {"name": "+ ring sizes 3-8", "game": {"max_tokens": 200, "max_open_rings": 4, "min_ring_len": 3,
                                              "max_ring_len": 8}},
    ]


@dataclass
class EvaluateConfig:
    reference: str = "data/drugs/standardized.csv"
    generator_config: str = "configs/default.yml"      # a run config: its `game` section and n-gram file are evaluated
    output_dir: str = "result/evaluation"
    seed: int = 0
    workers: Optional[int] = None                       # null = number of CPUs
    reach_sample: Optional[int] = 1500                  # reference molecules tried per variant (null = all)
    reach_node_limit: int = 30000                       # search budget per molecule (the terminal-state search gets a quarter)
    variants: list = field(default_factory=_default_variants)
    generate_count: int = 2000                          # playouts per heuristic weight
    heuristic_weights: list = field(default_factory=lambda: [1.0, 0.0])   # 1.0 = n-gram guided, 0.0 = uniform moves
    environment_min_count: int = 3                      # a neighbourhood is "seen" if this many reference molecules have it
    novelty_sample: int = 1500                          # molecules per novelty measurement

    def __post_init__(self):
        for variant in self.variants:
            unknown = sorted(set(variant) - {"name", "game"})
            if unknown or "name" not in variant:
                raise ValueError(f"a variant needs `name` and may have `game`, got {variant}")
        if self.reach_node_limit < 1 or self.generate_count < 0 or self.environment_min_count < 1:
            raise ValueError("reach_node_limit and environment_min_count must be >= 1, generate_count >= 0")

    @classmethod
    def from_yaml(cls, name) -> "EvaluateConfig":
        data = read_yaml(find_config(name))
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown key(s) {unknown} in the evaluation config (valid: {sorted(known)})")
        return cls(**data)


# ---------------------------------------------------------------- reachability

def _reach_task(task):
    index, smiles, node_limit = task
    try:
        return index, can_build(smiles, node_limit=node_limit)
    except Exception as error:                      # a molecule must never stop the whole evaluation
        return index, Reach(False, False, f"error: {type(error).__name__}: {error}")


def reason_categories(reason: str) -> list:
    """The individual reasons of a result: static reasons are listed as such, a search outcome counts as one."""
    if reason.startswith("static: "):
        return [r.strip() for r in reason[len("static: "):].split(";")]
    return [reason]


def run_reachability(config: EvaluateConfig, generator: Config, smiles: list, workers: int) -> dict:
    """{variant name: {"results": [Reach per molecule], "game": GameConfig, "seconds": float}}"""
    out = {}
    context = multiprocessing.get_context("fork")     # the workers inherit the game settings set below
    try:
        for variant in config.variants:
            game = dataclasses.replace(generator.game, **variant.get("game", {}))
            G.State.apply_game_settings(game)
            G.State.PRUNING_MOVE_TR = -1.0           # reachability asks what the rules allow, not what the n-grams like
            started = time.time()
            tasks = [(i, s, config.reach_node_limit) for i, s in enumerate(smiles)]
            results = [None] * len(smiles)
            with context.Pool(workers) as pool:
                for done, (i, result) in enumerate(pool.imap_unordered(_reach_task, tasks, chunksize=4), 1):
                    results[i] = result
                    if done % 250 == 0:
                        logger.info("reachability %s: %d/%d", variant["name"], done, len(tasks))
            out[variant["name"]] = {"results": results, "game": game, "seconds": time.time() - started}
            built = sum(r.built for r in results)
            logger.info("reachability %-28s built %d/%d (%.1f%%) in %.0fs", variant["name"], built, len(results),
                        100 * built / len(results), time.time() - started)
    finally:
        G.State.apply_game_settings(generator.game)
    return out


def summarize_reachability(smiles: list, outcome: dict) -> dict:
    summary = {}
    for name, data in outcome.items():
        results = data["results"]
        n = len(results)
        reasons = Counter()
        for r in results:
            if not r.built:
                for category in reason_categories(r.reason or "unknown"):
                    reasons[_generalize(category)] += 1
        summary[name] = {
            "molecules": n,
            "built": sum(r.built for r in results) / n,
            "built and terminal": sum(r.terminal for r in results) / n,
            "undecided (search limit)": sum(r.reason == "search-limit" for r in results) / n,
            "search exhausted": sum(r.reason == "search-exhausted" for r in results) / n,
            "static reasons": sum((r.reason or "").startswith("static") for r in results) / n,
            "reasons": reasons.most_common(),
            "seconds": data["seconds"],
        }
    return summary


def _generalize(category: str) -> str:
    """'ring of 3 atoms (minimum 5)' -> 'ring smaller than the minimum', so counts do not split by size."""
    if category.startswith("ring of"):
        return "ring smaller than the minimum size"
    if "ring closures" in category:
        return "more ring closures than labels"
    return category


# ---------------------------------------------------------------- generated molecules

def generate(count: int, heuristic_weight: float, seed: int) -> list:
    """Playouts of the generator as configured (n-gram pruning on). [(smiles, tokens, hit the token budget)]"""
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        state = playout(G.State.new(), heuristic_weight, rng)
        rows.append((state.to_smiles(), len(state.tokens), len(state.tokens) > G.State.MAX_TOKENS))
    return rows


# ---------------------------------------------------------------- report

def read_reference(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return [row["smiles"] for row in csv.DictReader(f)]


def format_report(config, generator, summary) -> str:
    lines = [f"# Generator evaluation", "",
             f"Generator config `{config.generator_config}`; reference `{config.reference}` "
             f"({summary['reference_size']} molecules). Seed {config.seed}.", ""]
    lines += ["## 1. Reachability of reference molecules", "",
              f"{summary['reach_sample_size']} reference molecules, n-gram pruning off, search budget "
              f"{config.reach_node_limit} nodes per molecule. 'built' = a legal move sequence gives exactly the molecule; "
              "'terminal' = ... and the sequence ends in a terminal state (a playout can end there). "
              "'undecided' = the budget ran out, so 'built' is a lower bound.", "",
              "| variant | built | built, terminal | undecided | search exhausted | static reason |", "|---|---|---|---|---|---|"]
    for name, s in summary["reachability"].items():
        lines.append(f"| {name} | {s['built']:.1%} | {s['built and terminal']:.1%} | {s['undecided (search limit)']:.1%} "
                     f"| {s['search exhausted']:.1%} | {s['static reasons']:.1%} |")
    first = next(iter(summary["reachability"].values()))
    lines += ["", "Why molecules are not built with the rules as configured (a molecule can have several static reasons):", "",
              "| reason | molecules |", "|---|---|"]
    n = first["molecules"]
    for reason, count in first["reasons"][:14]:
        lines.append(f"| {reason} | {count} ({count / n:.1%}) |")

    for weight, block in summary["generated"].items():
        lines += ["", f"## 2. Generated molecules, heuristic weight {weight}", "",
                  f"{block['count']} playouts: {block['valid']:.1%} valid, {block['unique']:.1%} unique, "
                  f"{block['hit budget']:.1%} ended through the token budget (so their size is decided by the budget, "
                  f"not by chemistry), mean {block['tokens']:.1f} tokens.", "",
                  "| property | reference mean | generated mean | KS distance | reference p10/p50/p90 | generated p10/p50/p90 |",
                  "|---|---|---|---|---|---|"]
        for row in block["comparison"]:
            fmt = (lambda v: f"{v:.1%}") if row["name"].startswith(("group:", "has ", "spiro", "bridgehead")) else (lambda v: f"{v:.2f}")
            lines.append(f"| {row['name']} | {fmt(row['reference_mean'])} | {fmt(row['generated_mean'])} | {row['ks']:.3f} "
                         f"| {'/'.join(f'{x:.2f}' for x in row['reference_p10_p50_p90'])} "
                         f"| {'/'.join(f'{x:.2f}' for x in row['generated_p10_p50_p90'])} |")
        env = block["unseen environments"]
        lines += ["", f"Molecules with an atom neighbourhood that fewer than {config.environment_min_count} reference molecules "
                      f"have: **{env['share']:.1%}** (reference itself, leave-one-out: {summary['reference_unseen_share']:.1%}). "
                      f"Most frequent: " + "; ".join(f"`{d}` x{c}" for d, c in env["most_common"]) + ".", "",
                  "Novelty (highest Tanimoto similarity, Morgan radius 2, to the reference):", "",
                  "| | mean | median | share >= 0.9 | share >= 0.7 | share < 0.4 |", "|---|---|---|---|---|---|"]
        for label, n_ in (("generated", block["novelty"]), ("reference, leave-one-out", summary["reference_novelty"])):
            lines.append(f"| {label} | {n_['mean']:.2f} | {n_['median']:.2f} | {n_['share >= 0.9']:.1%} "
                         f"| {n_['share >= 0.7']:.1%} | {n_['share < 0.4']:.1%} |")
    return "\n".join(lines) + "\n"


def run(config: EvaluateConfig) -> dict:
    generator = Config.from_yaml(config.generator_config)
    activate(generator)
    G.configure(generator)
    os.makedirs(config.output_dir, exist_ok=True)
    workers = config.workers or cpu_count()

    reference_smiles = read_reference(config.reference)
    reference = [m for m in (D.parse(s) for s in reference_smiles) if m is not None]
    summary = {"reference_size": len(reference), "generator_config": config.generator_config}

    # 1. reachability
    sampled = D.sample(reference_smiles, config.reach_sample, config.seed)
    summary["reach_sample_size"] = len(sampled)
    outcome = run_reachability(config, generator, sampled, workers)
    summary["reachability"] = summarize_reachability(sampled, outcome)
    with open(os.path.join(config.output_dir, "reachability.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "smiles", "built", "terminal", "reason", "nodes"])
        for name, data in outcome.items():
            for smiles, r in zip(sampled, data["results"]):
                writer.writerow([name, smiles, int(r.built), int(r.terminal), r.reason or "", r.nodes])

    # 2. generated molecules
    reference_descriptors = [D.descriptors(m) for m in reference]
    counts = D.environment_counts(reference)
    own = [m for m in D.sample(reference, config.novelty_sample, config.seed)]
    reference_fps = D.fingerprints(reference)
    summary["reference_unseen_share"] = _reference_unseen(own, counts, config.environment_min_count)
    summary["reference_novelty"] = D.novelty_summary(_leave_one_out(own, reference, reference_fps))
    summary["generated"] = {}
    for weight in config.heuristic_weights:
        started = time.time()
        rows = generate(config.generate_count, weight, config.seed)
        mols = [(D.parse(s), s) for s, _, _ in rows]
        valid = [(m, s) for m, s in mols if m is not None]
        with open(os.path.join(config.output_dir, f"generated_w{weight}.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["smiles", "tokens", "hit_budget"])
            writer.writerows(rows)
        valid_mols = [m for m, _ in valid]
        sample = D.sample(valid_mols, config.novelty_sample, config.seed)
        similarities = D.nearest_similarity(D.fingerprints(sample), reference_fps)
        summary["generated"][str(weight)] = {
            "count": len(rows),
            "valid": len(valid) / max(len(rows), 1),
            "unique": len({s for _, s in valid}) / max(len(valid), 1),
            "hit budget": sum(r[2] for r in rows) / max(len(rows), 1),
            "tokens": float(np.mean([r[1] for r in rows])) if rows else 0.0,
            "comparison": D.compare(reference_descriptors, [D.descriptors(m) for m in valid_mols]) if valid_mols else [],
            "unseen environments": D.unseen_environments(valid_mols, counts, config.environment_min_count),
            "novelty": D.novelty_summary(similarities) if len(similarities) else {},
        }
        logger.info("generated %d molecules with weight %s in %.0fs", len(rows), weight, time.time() - started)

    report = format_report(config, generator, summary)
    with open(os.path.join(config.output_dir, "report.md"), "w") as f:
        f.write(report)
    with open(os.path.join(config.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


def _reference_unseen(mols, counts, min_count) -> float:
    """Share of reference molecules with a neighbourhood that fewer than `min_count` OTHER reference molecules have."""
    flagged = 0
    for mol in mols:
        flagged += any(counts.get(e, 0) - 1 < min_count for e in D.environments(mol))
    return flagged / max(len(mols), 1)


def _leave_one_out(own, reference, reference_fps) -> np.ndarray:
    """Similarity of each of `own` (reference members) to the rest of the reference."""
    index = {id(m): i for i, m in enumerate(reference)}
    similarities = np.zeros(len(own))
    for k, mol in enumerate(own):
        fp = reference_fps[index[id(mol)]]
        sims = np.asarray(D.DataStructs.BulkTanimotoSimilarity(fp, reference_fps))
        sims[index[id(mol)]] = -1.0
        similarities[k] = sims.max()
    return similarities


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the molecule generator against a reference set of drugs "
                                                 "(see configs/evaluate.yml for every key).")
    parser.add_argument("--config", default=None, metavar="FILE",
                        help="YAML config file (a path, or a file name of configs/); default: the built-in defaults")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = EvaluateConfig.from_yaml(args.config) if args.config else EvaluateConfig()
    summary = run(config)
    logger.info("report written to %s", os.path.join(config.output_dir, "report.md"))
    print(open(os.path.join(config.output_dir, "report.md")).read())
    return summary


if __name__ == "__main__":
    main()
