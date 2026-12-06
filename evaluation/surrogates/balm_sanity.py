"""Is BALM set up correctly here? Predicts pKd for rows of the released BindingDB subset (its own training / test data,
so a good correlation is expected) and for the zero-shot MCL1 / Mpro sets of its few-shot benchmark.

    ~/.cache/dsmc-benchmark/env-balm/bin/python evaluation/surrogates/balm_sanity.py --data result/surrogates/dude_large/balm_bindingdb.csv
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_balm import DEFAULT_REPO, load  # noqa: E402


def rank(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    for r, i in enumerate(order):
        out[i] = r
    return out


def corr(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / (sum((x - ma) ** 2 for x in a) ** 0.5 * sum((y - mb) ** 2 for y in b) ** 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CSV with columns Drug, Target, Y")
    parser.add_argument("--rows", type=int, default=1500)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    args = parser.parse_args()
    import random
    import torch
    F = torch.nn.functional
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_, model, tok_p, tok_d, lower, upper, mc = load(args.repo, device)
    rows = list(csv.DictReader(open(args.data, newline="")))
    random.Random(0).shuffle(rows)
    rows = rows[:args.rows]
    cache, pred, truth = {}, [], []
    with torch.no_grad():
        for r in rows:
            seq = r["Target"]
            if seq not in cache:
                enc = tok_p(seq, return_tensors="pt", truncation=True, max_length=1024).to(device)
                p = model.protein_projection(model.protein_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])["pooler_output"])
                cache[seq] = F.relu(p) if model.relu_before_cosine else p
            enc = tok_d(r["Drug"], return_tensors="pt", truncation=True, max_length=512).to(device)
            d = model.drug_projection(model.drug_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])["pooler_output"])
            d = F.relu(d) if model.relu_before_cosine else d
            cos = F.cosine_similarity(cache[seq], d)
            pred.append(model.cosine_similarity_to_pkd(cos, pkd_upper_bound=upper, pkd_lower_bound=lower).item())
            truth.append(float(r["Y"]))
    print(f"{len(rows)} rows, {len(cache)} proteins: Pearson {corr(pred, truth):.3f}, Spearman {corr(rank(pred), rank(truth)):.3f}")


if __name__ == "__main__":
    main()
