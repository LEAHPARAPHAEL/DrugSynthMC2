"""Step 2: the real oracles' values for the benchmark molecules (what the surrogates are compared with).

    python -m evaluation.surrogates.label_oracles --molecules result/surrogates/molecules.csv \
        --oracle aizynthfinder|vina [--protein ar|her2] [--per-source 100] [--workers 2]

Uses the SAME code as the search (scoring.vina.docking_score, scoring.aizynth.AiZynthScorer) and the active
configuration (a YAML file given with --config, default Config()), so the numbers are what a search would see.
`vina` and `scrub.py` must be on PATH (CPU Vina is used when no Vina-GPU binary exists; it uses every core, so
docking runs one ligand at a time). Appends to `<out>/labels_<oracle>[_<protein>].csv` and skips molecules
already there, so an interrupted run resumes.
"""

import argparse
import csv
import logging
import multiprocessing
import os
import time

_CONFIG = None


class _Smiles:
    """Stands in for a State: the scorers only call to_smiles()."""

    def __init__(self, smiles):
        self.smiles = smiles

    def to_smiles(self):
        return self.smiles


def _init(config_path):
    global _CONFIG
    from settings.config import Config, activate, find_config
    _CONFIG = Config.from_yaml(find_config(config_path)) if config_path else Config()
    activate(_CONFIG)
    logging.getLogger().setLevel(logging.ERROR)


def _label(task):
    oracle, protein, smiles = task
    start = time.time()
    if oracle == "vina":
        from scoring.vina import docking_score
        raw = docking_score(protein, smiles, _CONFIG.search_depth)
    else:
        from scoring.aizynth import AiZynthScorer
        raw = AiZynthScorer().score(_Smiles(smiles))
    return smiles, raw, round(time.time() - start, 2)


def pick(rows, per_source):
    """The first `per_source` molecules of every source, interleaved (a, b, a, b, ...), so that an interrupted run
    still has every population. The generator already randomized the order within a source."""
    by_source = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)
    lists = [v[:per_source] for v in by_source.values()]
    out = []
    for i in range(per_source):
        out += [lst[i] for lst in lists if i < len(lst)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--molecules", default="result/surrogates/molecules.csv")
    parser.add_argument("--oracle", required=True, choices=("vina", "aizynthfinder"))
    parser.add_argument("--protein", default="ar")
    parser.add_argument("--per-source", type=int, default=100)
    parser.add_argument("--workers", type=int, default=None, help="default: 1 for vina, 2 for aizynthfinder (5 GB each)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None, help="folder of the label files (default: the molecules file's folder)")
    args = parser.parse_args()

    out_dir = args.out or os.path.dirname(args.molecules)
    name = "labels_vina_" + args.protein if args.oracle == "vina" else "labels_aizynthfinder"
    out_path = os.path.join(out_dir, name + ".csv")
    with open(args.molecules, newline="") as handle:
        rows = pick(list(csv.DictReader(handle)), args.per_source)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, newline="") as handle:
            done = {r["smiles"] for r in csv.DictReader(handle)}
    todo = [(args.oracle, args.protein, r["smiles"]) for r in rows if r["smiles"] not in done]
    print(f"{len(rows)} molecules selected, {len(done)} already labelled, {len(todo)} to do -> {out_path}", flush=True)
    if not todo:
        return
    workers = args.workers or (1 if args.oracle == "vina" else 2)
    new_file = not os.path.exists(out_path)
    ctx = multiprocessing.get_context("spawn")
    start = time.time()
    with open(out_path, "a", newline="") as handle, ctx.Pool(workers, initializer=_init, initargs=(args.config,)) as pool:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["smiles", "raw", "seconds"])
        for i, (smiles, raw, seconds) in enumerate(pool.imap(_label, todo), 1):
            writer.writerow([smiles, raw, seconds])
            handle.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {(time.time() - start) / i:.1f} s/molecule", flush=True)


if __name__ == "__main__":
    main()
