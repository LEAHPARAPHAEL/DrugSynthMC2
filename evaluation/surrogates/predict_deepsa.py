"""Step 3b: DeepSA predictions for the benchmark molecules. Runs in its own environment (autogluon.multimodal 1.2).

    ~/.cache/dsmc-benchmark/env-deepsa/bin/python predict_deepsa.py --molecules result/surrogates/molecules.csv \
        --out result/surrogates/pred_deepsa.csv [--sanity]

DeepSA (Wang et al., J Cheminform 2023, github.com/Shihang-Wang-58/DeepSA, MIT; the weights are in the repository, folder
DeepSA_model): a SMILES language model (SmELECTRA) fine-tuned to classify molecules as easy (es) or hard (hs) to
synthesize. The labels of its 800 000 training molecules come from the retrosynthesis planner Retro* (easy = a route
of at most 10 steps) and from the SYBA set (purchasable ZINC molecules versus Nonpher-generated hard ones).
Output: smiles, p_hs (probability of "hard to synthesize"; lower = easier).

--sanity first scores the first 400 molecules of the repository's own test set TS3 and prints the AUROC, to show that the
model loads and works in this environment (the paper reports AUROC about 0.9 on TS3 for its best models).
"""

import argparse
import csv
import os
import time

DEFAULT_REPO = os.path.expanduser("~/.cache/dsmc-benchmark/DeepSA")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--molecules", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--sanity", action="store_true")
    args = parser.parse_args()

    import pandas as pd
    import torch
    from autogluon.multimodal import MultiModalPredictor
    predictor = MultiModalPredictor.load(path=os.path.join(args.repo, "DeepSA_model"), verbosity=0)
    print("device:", "cuda" if torch.cuda.is_available() else "cpu", flush=True)

    if args.sanity:
        from sklearn.metrics import roc_auc_score
        ts3 = pd.read_csv(os.path.join(args.repo, "data", "TS3.csv")).sample(400, random_state=0)
        proba = predictor.predict_proba(ts3[["smiles"]], as_pandas=True)
        print("proba columns:", list(proba.columns))
        print(f"sanity: AUROC on 400 molecules of TS3 (hs = positive) = "
              f"{roc_auc_score((ts3['label'] == 'hs').astype(int), proba['hs'].to_numpy()):.3f}", flush=True)

    with open(args.molecules, newline="") as handle:
        frame = pd.DataFrame({"smiles": [r["smiles"] for r in csv.DictReader(handle)]})
    start = time.time()
    proba = predictor.predict_proba(frame, as_pandas=True)
    seconds = time.time() - start
    frame["p_hs"] = proba["hs"].to_numpy()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"{len(frame)} molecules in {seconds:.1f} s ({len(frame) / seconds:.0f}/s); p_hs mean {frame['p_hs'].mean():.3f}")


if __name__ == "__main__":
    main()
