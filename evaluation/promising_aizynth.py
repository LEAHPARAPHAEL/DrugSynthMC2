"""AiZynthFinder on the promising molecules, results written into `result/promising_molecules/promising.csv` (and `for_chemist.csv`).

    PYTHONPATH=. .venv/bin/python evaluation/promising_aizynth.py [--select chemist|tier1|both|tier2:N] [--workers 3] [--force]

Selection: `chemist` = the molecules with a `for_chemist` note, `tier1` = registry tier 1, `both` (default) = their union, `tier2:N` = also the N best tier-2 molecules by
binding consensus. A molecule that already has an `az_standard_solved` value is skipped unless `--force`. Two searches per molecule, as in `top_check.py`: the config limits
(`configs/campaign_sample_net4.yml`) and strict (200 iterations, 120 s). The molecules are split over `--workers` processes (each loads its own AiZynthFinder, about 2-3 GB).
Columns added: az_standard_solved / _top_score / _steps and az_strict_solved / _top_score / _steps (solved = a route to purchasable building blocks was found; None = the search failed).
The file is rewritten after every finished chunk, so a stopped run keeps what it has. A rerun of `evaluation/promising_molecules.py` keeps these columns.
"""
import argparse
import logging
import multiprocessing as mp
import os

import pandas as pd

PATH = "result/promising_molecules/promising.csv"
CONFIG = "configs/campaign_sample_net4.yml"
COLS = [f"az_{t}_{k}" for t in ("standard", "strict") for k in ("solved", "top_score", "steps")]


def _work(smiles):
    """In a worker process: both searches on a list of molecules. Returns {smiles: {column: value}}."""
    from evaluation.top_check import aizynth
    from settings.config import Config, activate
    config = Config.from_yaml(CONFIG)
    activate(config)
    out = {s: {} for s in smiles}
    for tag, it, sec in (("standard", config.aizynthfinder.iteration_limit, config.aizynthfinder.time_limit), ("strict", 200, 120)):
        for s, (solved, score, steps) in zip(smiles, aizynth(smiles, it, sec)):
            out[s].update({f"az_{tag}_solved": solved, f"az_{tag}_top_score": score, f"az_{tag}_steps": steps})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", default="both")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    d = pd.read_csv(PATH)
    for c in COLS:
        if c not in d:
            d[c] = None
    chem = d.notes.fillna("").str.startswith("for_chemist")
    pick = {"chemist": chem, "tier1": d.tier == 1, "both": chem | (d.tier == 1)}.get(a.select)
    if pick is None:                                                         # tier2:N
        n = int(a.select.split(":")[1])
        t2 = d[d.tier == 2].sort_values("binding_consensus", ascending=False).head(n).index
        pick = chem | (d.tier == 1) | d.index.isin(t2)
    todo = d[pick & (a.force | d.az_standard_solved.isna())].smiles.drop_duplicates().tolist()
    logging.info("%d molecules to search (%d workers)", len(todo), a.workers)
    chunks = [todo[i::a.workers] for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for res in pool.imap_unordered(_work, [c for c in chunks if c]):
            d = pd.read_csv(PATH)
            for c in COLS:
                if c not in d:
                    d[c] = None
            for smi, vals in res.items():
                for k, v in vals.items():
                    d.loc[d.smiles == smi, k] = v
            d.to_csv(PATH, index=False)
            logging.info("chunk of %d molecules written", len(res))
    d = pd.read_csv(PATH)
    ch = pd.read_csv("result/promising_molecules/for_chemist.csv").drop(columns=[c for c in COLS if c in pd.read_csv("result/promising_molecules/for_chemist.csv")])
    ch = ch.merge(d.drop_duplicates("smiles")[["smiles"] + COLS], on="smiles", how="left")
    ch.to_csv("result/promising_molecules/for_chemist.csv", index=False)
    done = d[d.az_standard_solved.notna()]
    logging.info("searched %d molecules; solved (config limits) %d, solved (strict) %d", len(done), int(done.az_standard_solved.astype(bool).sum()), int(done.az_strict_solved.astype(bool).sum()))


if __name__ == "__main__":
    main()
