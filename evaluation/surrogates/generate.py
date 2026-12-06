"""Step 1: the molecules the surrogates are tested on, generated the way the search would produce them.

Two populations (both from the configured generator, default the graph generator):
  nmcs_l1   NMCS at level 1 with Lipinskiness as the only scorer (what the owner asked for): drug-like molecules
            that no training set contains. Lipinskiness saturates, so these molecules are a narrow slice.
  playout   plain playouts with the prior (no search): a wider control population. A correlation measured on the
            narrow slice alone can be much weaker than the same model's correlation on the full range (range
            restriction); having both shows which of the two is happening.

    python -m evaluation.surrogates.generate --out result/surrogates/molecules.csv [--generator graph]
        [--nmcs 200] [--playouts 200] [--workers 6] [--seed 0]
"""

import argparse
import csv
import logging
import multiprocessing
import os
import random

_CONFIG = None
WIDTH = 8


def _init(generator, ngrams_file, width=8):
    global _CONFIG
    from search.base import setup_process
    from settings.config import Config
    _CONFIG = Config(generator=generator, level=1, workers=1, width=width, **({"ngrams_file": ngrams_file} if ngrams_file else {}))
    setup_process(_CONFIG)
    logging.getLogger().setLevel(logging.WARNING)


def _one(task):
    kind, seed = task
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from scoring import registry
    from scoring.cache import ScoreCache
    from scoring.lipinski import LipinskiScorer
    from search.base import make_search, new_state, playout
    from utils.smiles_utils import get_valid_smiles

    random.seed(seed)
    if kind == "nmcs_l1":
        search = make_search(_CONFIG, registry.ScorerContext(protein="ar"), f"gen_{seed}", ScoreCache())
        state = search.run(new_state())
    else:
        state = playout(new_state(), _CONFIG.heuristic_weight, random.Random(seed))
    smiles = get_valid_smiles(state)
    if smiles is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return {"smiles": smiles, "source": kind, "seed": seed, "lipinski": round(LipinskiScorer().score(state), 4),
            "heavy_atoms": mol.GetNumHeavyAtoms(), "mol_weight": round(Descriptors.MolWt(mol), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="result/surrogates/molecules.csv")
    parser.add_argument("--generator", default="graph", choices=("graph", "tokens"))
    parser.add_argument("--ngrams-file", default=None, help="tokens generator only")
    parser.add_argument("--nmcs", type=int, default=200)
    parser.add_argument("--width", type=int, default=8, help="candidate moves sampled per NMCS node (0 = all legal moves: 100 s per molecule with the graph generator, 3 s with 8)")
    parser.add_argument("--playouts", type=int, default=200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # fit / load the generator's data once here, so the workers only read the cache
    _init(args.generator, args.ngrams_file, args.width)
    tasks = [("nmcs_l1", args.seed + i) for i in range(args.nmcs)] + \
            [("playout", 10_000 + args.seed + i) for i in range(args.playouts)]
    ctx = multiprocessing.get_context("spawn")
    rows, seen = [], set()
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.generator, args.ngrams_file, args.width)) as pool:
        for row in pool.imap(_one, tasks):
            if row is not None and row["smiles"] not in seen:
                seen.add(row["smiles"])
                rows.append(row)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["smiles", "source", "seed", "lipinski", "heavy_atoms", "mol_weight"])
        writer.writeheader()
        writer.writerows(rows)
    for kind in ("nmcs_l1", "playout"):
        sub = [r for r in rows if r["source"] == kind]
        if sub:
            sizes = sorted(r["heavy_atoms"] for r in sub)
            print(f"{kind}: {len(sub)} unique molecules, heavy atoms {sizes[0]}-{sizes[-1]} (median {sizes[len(sizes)//2]}), "
                  f"mean Lipinskiness {sum(r['lipinski'] for r in sub) / len(sub):.2f}")


if __name__ == "__main__":
    main()
