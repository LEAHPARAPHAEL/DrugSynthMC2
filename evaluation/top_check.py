"""Independent check of the best molecules of finished campaign runs: AiZynthFinder (retrosynthesis) and Boltz-2 (binding).

    python -m evaluation.top_check --config configs/campaign_gnrpa_boltz.yml --runs campaign_gnrpa_night campaign_gnrpa_night2

Takes the `top` molecules of each run's buffer by `genscore_mean` (or by the product reward with `--rank-config`), runs AiZynthFinder twice (the search's own settings and a
stricter one) and Boltz-2 (the `oracle.boltz2` section of the config), and writes `result/top_check/top_check.csv`.
"""

import argparse
import csv
import json
import logging
import os

from settings.config import Config, activate

logger = logging.getLogger("top_check")


def top_molecules(config, run, top, column="genscore_mean", rank_config=None):
    """The `top` molecules of a run's buffer by `column`, or, with `rank_config`, by the search's product reward
    (`policy_components()` of that config, the label component read from the surrogate target column)."""
    path = os.path.join(config.run_path(config.paths.buffer_dir).replace(config.run_name, run), "labels.jsonl")
    merged = {}                                                    # one record per label batch: merge them per molecule
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            row = merged.setdefault(r["smiles"], {"smiles": r["smiles"], "round": r["round"], "values": {}})
            row["values"].update(r["values"])
    rows = [r for r in merged.values() if r["values"].get(column) is not None]
    if rank_config is None:
        rows.sort(key=lambda r: -r["values"][column])
    else:
        from learning.rewards import product_rewards
        rewards = product_rewards(rank_config.policy_components(), rank_config.product.floor, rows,
                                  [r["values"][column] for r in rows])
        for r, reward in zip(rows, rewards):
            r["reward"] = float(reward)
        rows = sorted((r for r in rows if r["reward"] == r["reward"]), key=lambda r: -r["reward"])
    return [{"run": run, "smiles": r["smiles"], "round": r["round"], column: r["values"][column],
             "unidock_affinity": r["values"].get("unidock_affinity"), "sa_score": r["values"].get("sa_score"),
             "qed": r["values"].get("qed"), "reward": r.get("reward")} for r in rows[:top]]


def aizynth(smiles, iteration_limit, time_limit):
    """(solved, top_score, number of reaction steps of the best route) of one AiZynthFinder search."""
    import scoring.aizynth as az
    from settings.config import active

    settings = active().aizynthfinder
    settings.iteration_limit, settings.time_limit = iteration_limit, time_limit
    az._finder = None                                              # rebuild the finder with the new limits
    out = []
    for smi in smiles:
        try:
            finder = az._get_finder()
            finder.target_smiles = smi
            finder.tree_search()
            finder.build_routes()
            stats = finder.extract_statistics()
            solved = bool(stats.get("is_solved", False))
            out.append((solved, stats.get("top_score"), stats.get("number_of_steps") if solved else None))
        except Exception as e:                                     # a failure is reported, not hidden
            logger.error("AiZynthFinder failed on %s: %s: %s", smi, type(e).__name__, e)
            out.append((None, None, None))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--rank-config", help="rank by the product reward of this config (e.g. configs/campaign_gnrpa_night3.yml)")
    parser.add_argument("--column", default="genscore_mean", help="buffer column to rank by (e.g. binding_consensus)")
    parser.add_argument("--out", default="result/top_check")
    parser.add_argument("--skip-boltz", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = Config.from_yaml(args.config)
    activate(config)
    rank_config = Config.from_yaml(args.rank_config) if args.rank_config else None
    mols = [m for run in args.runs for m in top_molecules(config, run, args.top, column=args.column, rank_config=rank_config)]
    smiles = [m["smiles"] for m in mols]
    os.makedirs(args.out, exist_ok=True)
    logger.info("%d molecules from %d runs", len(mols), len(args.runs))

    for tag, iterations, seconds in (("standard", config.aizynthfinder.iteration_limit, config.aizynthfinder.time_limit),
                                     ("strict", 200, 120)):
        for m, (solved, score, steps) in zip(mols, aizynth(smiles, iterations, seconds)):
            m[f"az_{tag}_solved"], m[f"az_{tag}_top_score"], m[f"az_{tag}_steps"] = solved, score, steps
        logger.info("AiZynthFinder %s done: %d solved", tag, sum(1 for m in mols if m[f"az_{tag}_solved"]))
        _write(mols, args.out)

    if not args.skip_boltz:
        from oracles.boltz2 import Boltz2Oracle
        oracle = Boltz2Oracle(config.protein, config)
        try:
            rows = oracle.label(smiles)
        finally:
            oracle.close()
        for m, row in zip(mols, rows):
            m["boltz2_prob"], m["boltz2_pic50"] = row.get("boltz2_prob"), row.get("boltz2_pic50")
        _write(mols, args.out)
    logger.info("done: %s", os.path.join(args.out, "top_check.csv"))


def _write(mols, out):
    keys = []
    for m in mols:
        keys += [k for k in m if k not in keys]
    with open(os.path.join(out, "top_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(mols)


if __name__ == "__main__":
    main()
