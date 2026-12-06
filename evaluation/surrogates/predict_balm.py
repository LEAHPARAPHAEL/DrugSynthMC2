"""Step 3a: BALM predictions (pKd) for the benchmark molecules. Runs in its own environment (torch, transformers, peft).

    ~/.cache/dsmc-benchmark/env-balm/bin/python predict_balm.py --molecules result/surrogates/molecules.csv \
        --sequences result/surrogates/sequences.json --out result/surrogates/pred_balm.csv

BALM (Gorantla et al., JCIM 2025, github.com/meyresearch/BALM, MIT; weights BALM/bdb-cleaned-r-esm-lokr-chemberta-loha-cosinemse
on Hugging Face): ESM-2 150M for the protein, ChemBERTa-2 77M for the SMILES, both with low-rank adapters, a linear projection of
each to a shared space, and the cosine similarity of the two mapped linearly onto pKd [2, 10]. The protein side
does not depend on the molecule, so it is embedded once per protein and only the SMILES encoder runs per molecule
(the result is checked against the repository's own forward pass on a few molecules).

Output columns: smiles, protein, cosine, pkd (higher = stronger predicted binding).
"""

import argparse
import csv
import json
import os
import sys
import time

DEFAULT_REPO = os.path.expanduser("~/.cache/dsmc-benchmark/BALM")


def load(repo, device):
    sys.path.insert(0, repo)
    import torch
    from transformers import AutoTokenizer
    from balm import common_utils
    from balm.configs import Configs
    from balm.models import BALM
    from balm.models.utils import load_pretrained_pkd_bounds, load_trained_model

    configs = Configs(**common_utils.load_yaml(os.path.join(repo, "default_configs", "balm_peft.yaml")))
    mc = configs.model_configs
    model = BALM(mc)
    model = load_trained_model(model, mc, is_training=False)
    model.to(device).eval()
    lower, upper = load_pretrained_pkd_bounds(mc.checkpoint_path)
    tok_p = AutoTokenizer.from_pretrained(mc.protein_model_name_or_path)
    tok_d = AutoTokenizer.from_pretrained(mc.drug_model_name_or_path)
    return torch, model, tok_p, tok_d, lower, upper, mc


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--molecules", required=True)
    parser.add_argument("--sequences", required=True, help='JSON {"name": "SEQUENCE"}; each name is one output protein')
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch, model, tok_p, tok_d, lower, upper, mc = load(args.repo, device)
    print(f"device {device}; pKd bounds {lower:.2f}..{upper:.2f}", flush=True)
    F = torch.nn.functional

    with open(args.molecules, newline="") as handle:
        smiles = [r["smiles"] for r in csv.DictReader(handle)]
    sequences = json.load(open(args.sequences))

    def protein_embedding(seq):
        enc = tok_p(seq, return_tensors="pt", truncation=True, max_length=mc.model_hyperparameters.protein_max_seq_len).to(device)
        out = model.protein_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])["pooler_output"]
        out = model.protein_projection(out)
        return F.relu(out) if model.relu_before_cosine else out

    def drug_embedding(batch):
        enc = tok_d(batch, return_tensors="pt", padding=True, truncation=True,
                    max_length=mc.model_hyperparameters.drug_max_seq_len).to(device)
        out = model.drug_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])["pooler_output"]
        out = model.drug_projection(out)
        return F.relu(out) if model.relu_before_cosine else out

    rows, seconds = [], 0.0
    with torch.no_grad():
        # consistency with the repository's own forward pass (batch of one, as in its notebook)
        name0, seq0 = next(iter(sequences.items()))
        for smi in smiles[:3]:
            p_in, d_in = tok_p(seq0, return_tensors="pt").to(device), tok_d(smi, return_tensors="pt").to(device)
            ref = model({"protein_input_ids": p_in["input_ids"], "protein_attention_mask": p_in["attention_mask"],
                         "drug_input_ids": d_in["input_ids"], "drug_attention_mask": d_in["attention_mask"]})["cosine_similarity"]
            mine = F.cosine_similarity(protein_embedding(seq0), drug_embedding([smi]))
            assert torch.allclose(ref, mine, atol=1e-4), (ref, mine)
        print("batched embedding == repository forward pass (3 molecules checked)", flush=True)

        for name, seq in sequences.items():
            p = protein_embedding(seq)
            start = time.time()
            for i in range(0, len(smiles), args.batch):
                batch = smiles[i:i + args.batch]
                cos = F.cosine_similarity(p.expand(len(batch), -1), drug_embedding(batch))
                pkd = model.cosine_similarity_to_pkd(cos, pkd_upper_bound=upper, pkd_lower_bound=lower)
                rows += [(s, name, round(c, 6), round(k, 4)) for s, c, k in zip(batch, cos.tolist(), pkd.tolist())]
            if device == "cuda":
                torch.cuda.synchronize()
            seconds += time.time() - start
            print(f"{name}: {len(smiles)} molecules, protein of {len(seq)} residues", flush=True)
    print(f"throughput {len(rows) / seconds:.0f} predictions/s on {device} (batch {args.batch}, protein embedding precomputed)")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "protein", "cosine", "pkd"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
