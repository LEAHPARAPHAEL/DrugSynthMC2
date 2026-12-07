"""The fine-tuning test: is BALM's pretraining worth keeping, or is a model trained directly on AR data enough?

Runs in the BALM environment (torch, transformers, peft, scikit-learn, rdkit):

    cd /home/raph/dsmc && ~/.cache/dsmc-benchmark/env-balm/bin/python -m evaluation.surrogates.finetune.run \
        --out result/surrogates/finetune [--seeds 0 1 2] [--sizes 100 300 1000 0] [--decoys 0 1]

Models (all predict a pKd for the one fixed target, the androgen receptor, so the protein side is a constant vector):
  zero_shot   BALM as released (no training on our data)
  balm_ft     BALM's drug tower, projection and target vector, then trained on the data (BindingDB pretraining kept)
  balm_proj   BALM's few-shot protocol (paper, Fig. 3): the drug tower is FROZEN, only the projection layer and the target vector
              (262k parameters) are trained; head learning rate 3e-4 (balm_proj_hi: 1e-3, the paper gives none)
  chemberta   the same network with ChemBERTa-2's weights but without BALM's BindingDB training (fresh projection)
  scratch     the same architecture with random weights (no pretraining at all)
  rf_ecfp     random forest on ECFP4 counts (the classical model trained directly on the data)
  ridge_balm  ridge regression on BALM's frozen 256-d drug embedding (what its pretrained representation alone is worth)
Training data: scaffold-split ChEMBL androgen-receptor ligands (first N of the shuffled training part; 0 = all), optionally
plus the same number of DUD-E decoys labelled pKd 4 (assumed non-binders). Validation (early stopping): the val split, plus
200 held-out decoys when decoys are used. Test: the test split and 2000 held-out DUD-E decoys, never seen in training.
Metrics: Spearman on the test ligands; AUROC potent (pChEMBL >= 7) vs held-out decoys; AUROC potent vs weak (< 6) ligands.
"""

import argparse
import copy
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evaluation", "surrogates"))

from evaluation.surrogates.compare import auroc, rankdata   # noqa: E402
from evaluation.surrogates.finetune import data as D        # noqa: E402

PKD_LOW, PKD_HIGH = 2.0, 10.0       # BALM's BindingDB scale: cosine -1..1 <-> pKd 2..10
DECOY_PKD = 4.0
FIELDS = ["model", "seed", "n_train", "decoys", "spearman", "auroc_decoys", "auroc_weak", "epochs", "seconds"]
LR = {"balm_ft": (3e-5, 3e-4), "chemberta": (1e-4, 1e-3), "scratch": (3e-4, 1e-3),
      "balm_proj": (0.0, 3e-4), "balm_proj_hi": (0.0, 1e-3)}      # (tower, head); tower rate 0 = frozen
FROZEN_TOWER = ("balm_proj", "balm_proj_hi")


def scale(pkd):
    return (np.asarray(pkd, float) - PKD_LOW) / (PKD_HIGH - PKD_LOW) * 2 - 1


def unscale(cos):
    return (np.asarray(cos, float) + 1) / 2 * (PKD_HIGH - PKD_LOW) + PKD_LOW


def metrics(pred_test, test_rows, pred_decoys):
    y = np.array([r["pchembl"] for r in test_rows])
    pred_test = np.asarray(pred_test)
    rho = float(np.corrcoef(rankdata(pred_test), rankdata(y))[0, 1])
    potent, weak = y >= D.ACTIVE, y < D.WEAK
    a_weak = auroc(np.r_[pred_test[potent], pred_test[weak]], np.r_[np.ones(potent.sum(), bool), np.zeros(weak.sum(), bool)])
    a_decoy = auroc(np.r_[pred_test[potent], pred_decoys], np.r_[np.ones(potent.sum(), bool), np.zeros(len(pred_decoys), bool)])
    return rho, a_decoy, a_weak


class Net:
    """cosine(drug tower -> projection, target vector), mapped onto pKd like BALM."""

    def __init__(self, torch, drug, projection, target, dropout=0.3):
        self.torch = torch
        self.module = torch.nn.ModuleDict({"drug": drug, "proj": projection})
        self.target = torch.nn.Parameter(target.clone())
        self.drop = torch.nn.Dropout(dropout)

    def to(self, device):
        self.module.to(device)
        self.target.data = self.target.data.to(device)
        return self

    def parameters_by_group(self):
        head = list(self.module["proj"].parameters()) + [self.target]
        tower = [p for p in self.module["drug"].parameters()]
        return tower, head

    def embed(self, ids, mask):
        out = self.module["drug"](input_ids=ids, attention_mask=mask)["pooler_output"]
        return self.module["proj"](self.drop(out))

    def cosine(self, ids, mask):
        return self.torch.nn.functional.cosine_similarity(self.embed(ids, mask), self.target.unsqueeze(0).expand(ids.shape[0], -1))


class Context:
    def __init__(self, device):
        import torch
        from transformers import AutoConfig, AutoModel
        from predict_balm import DEFAULT_REPO, load
        self.torch, self.device = torch, device
        _, self.balm, self.tok_p, self.tok_d, _, _, self.mc = load(DEFAULT_REPO, device)
        seq = __import__("json").load(open(os.path.join(ROOT, "result/surrogates/sequences_full.json")))["ar"]
        with torch.no_grad():
            enc = self.tok_p(seq, return_tensors="pt", truncation=True, max_length=1024).to(device)
            pooled = self.balm.protein_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])["pooler_output"]
            self.balm_target = self.balm.protein_projection(pooled)[0].detach().cpu()
        self.balm_drug = copy.deepcopy(self.balm.drug_model).cpu()
        self.balm_proj = copy.deepcopy(self.balm.drug_projection).cpu()
        self.AutoModel, self.AutoConfig = AutoModel, AutoConfig
        self.name = self.mc.drug_model_name_or_path
        self.cache = {}

    def tokens(self, smiles):
        out = []
        for s in smiles:
            if s not in self.cache:
                self.cache[s] = self.tok_d(s, truncation=True, max_length=256)["input_ids"]
            out.append(self.cache[s])
        return out

    def batch(self, token_lists):
        torch = self.torch
        n = max(len(t) for t in token_lists)
        pad = self.tok_d.pad_token_id
        ids = torch.full((len(token_lists), n), pad, dtype=torch.long)
        mask = torch.zeros((len(token_lists), n), dtype=torch.long)
        for i, t in enumerate(token_lists):
            ids[i, :len(t)] = torch.tensor(t)
            mask[i, :len(t)] = 1
        return ids.to(self.device), mask.to(self.device)

    def make(self, kind, seed):
        torch = self.torch
        torch.manual_seed(seed)
        if kind == "balm_ft" or kind in FROZEN_TOWER:
            drug, proj, target = copy.deepcopy(self.balm_drug), copy.deepcopy(self.balm_proj), self.balm_target
            for p in drug.parameters():
                p.requires_grad = kind not in FROZEN_TOWER
        elif kind == "chemberta":
            drug = self.AutoModel.from_pretrained(self.name)
            proj, target = torch.nn.Linear(384, 256), torch.randn(256)
        else:
            drug = self.AutoModel.from_config(self.AutoConfig.from_pretrained(self.name))
            proj, target = torch.nn.Linear(384, 256), torch.randn(256)
        return Net(torch, drug, proj, target).to(self.device)

    def predict(self, net, smiles, batch=256):
        torch = self.torch
        net.module.eval()
        toks = self.tokens(smiles)
        out = []
        with torch.no_grad():
            for i in range(0, len(toks), batch):
                ids, mask = self.batch(toks[i:i + batch])
                out.append(net.cosine(ids, mask).float().cpu().numpy())
        return unscale(np.concatenate(out))

    def embed(self, net, smiles, batch=256):
        torch = self.torch
        net.module.eval()
        toks = self.tokens(smiles)
        out = []
        with torch.no_grad():
            for i in range(0, len(toks), batch):
                ids, mask = self.batch(toks[i:i + batch])
                out.append(net.embed(ids, mask).float().cpu().numpy())
        return np.concatenate(out)

    def fit(self, net, kind, train, val, seed, max_epochs=40, patience=6, batch_size=32):
        """train / val: (smiles list, pKd array). Early stopping on the validation MSE; returns (best epoch, seconds)."""
        torch = self.torch
        lr_tower, lr_head = LR[kind]
        tower, head = net.parameters_by_group()
        groups = [{"params": head, "lr": lr_head}]
        if kind not in FROZEN_TOWER:
            groups.insert(0, {"params": [p for p in tower if p.requires_grad], "lr": lr_tower})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        toks, y = self.tokens(train[0]), scale(train[1])
        vtoks, vy = self.tokens(val[0]), scale(val[1])
        rng = np.random.default_rng(seed)
        best, best_state, bad, start = float("inf"), None, 0, time.time()
        for epoch in range(1, max_epochs + 1):
            net.module.train()
            if kind in FROZEN_TOWER:
                net.module["drug"].eval()         # a frozen tower must not run its dropout
            order = rng.permutation(len(toks))
            for i in range(0, len(order), batch_size):
                idx = order[i:i + batch_size]
                ids, mask = self.batch([toks[j] for j in idx])
                target = torch.tensor(y[idx], dtype=torch.float32, device=self.device)
                loss = torch.nn.functional.mse_loss(net.cosine(ids, mask), target)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.module.eval()
            with torch.no_grad():
                pred = np.concatenate([net.cosine(*self.batch(vtoks[i:i + 256])).float().cpu().numpy() for i in range(0, len(vtoks), 256)])
            mse = float(np.mean((pred - vy) ** 2))
            if mse < best - 1e-5:
                best, bad = mse, 0
                best_state = ({k: v.detach().clone() for k, v in net.module.state_dict().items()}, net.target.detach().clone())
            else:
                bad += 1
                if bad >= patience:
                    break
        net.module.load_state_dict(best_state[0])
        net.target.data = best_state[1]
        return epoch - bad, time.time() - start


def ecfp(smiles, bits=2048):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    return np.array([gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="result/surrogates/finetune")
    parser.add_argument("--data", default="result/surrogates/finetune/ar_ligands.csv")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 300, 1000, 0], help="training ligands; 0 = all")
    parser.add_argument("--decoys", type=int, nargs="+", default=[0, 1], help="1 = add as many DUD-E decoys as ligands")
    parser.add_argument("--models", nargs="+", default=["zero_shot", "balm_ft", "chemberta", "scratch", "rf_ecfp", "ridge_balm"])
    args = parser.parse_args()

    import torch
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = Context(device)
    os.makedirs(args.out, exist_ok=True)
    rows = D.load_ligands(args.data)
    decoy_pool, test_decoys = D.load_decoys(os.path.join(ROOT, "result/surrogates/dude"), os.path.join(ROOT, "result/surrogates/dude_large"))
    val_decoys, train_decoys = decoy_pool[-200:], decoy_pool[:-200]
    out_path = os.path.join(args.out, "results.csv")
    done = set()
    if os.path.exists(out_path):
        done = {(r["model"], r["seed"], r["n_train"], r["decoys"]) for r in csv.DictReader(open(out_path))}
    handle = open(out_path, "a", newline="")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    if not done:
        writer.writeheader()

    zero = ctx.make("balm_ft", 0)             # BALM as released (no training)
    for seed in args.seeds:
        train_all, val_rows, test_rows = D.split(rows, seed)
        rng = np.random.default_rng(100 + seed)
        train_all = [train_all[i] for i in rng.permutation(len(train_all))]
        test_smiles = [r["smiles"] for r in test_rows]
        for use_decoys in args.decoys:
            for n in args.sizes:
                train = train_all[:n] if n else train_all
                smiles = [r["smiles"] for r in train]
                pkd = [r["pchembl"] for r in train]
                if use_decoys:
                    smiles += train_decoys[:len(train)]
                    pkd += [DECOY_PKD] * len(train)
                vs = [r["smiles"] for r in val_rows] + (val_decoys if use_decoys else [])
                vp = [r["pchembl"] for r in val_rows] + ([DECOY_PKD] * len(val_decoys) if use_decoys else [])
                for model in args.models:
                    key = (model, str(seed), str(n or len(train_all)), str(use_decoys))
                    if key in done or (model == "zero_shot" and (n != args.sizes[0] or use_decoys)):
                        continue                  # zero-shot needs no training data: one row per seed (reported at every size)
                    start, epochs = time.time(), 0
                    if model == "zero_shot":
                        key = (model, str(seed), "0", "0")
                        pred, pred_d = ctx.predict(zero, test_smiles), ctx.predict(zero, test_decoys)
                    elif model in LR:
                        net = ctx.make(model, seed)
                        epochs, _ = ctx.fit(net, model, (smiles, pkd), (vs, vp), seed)
                        pred, pred_d = ctx.predict(net, test_smiles), ctx.predict(net, test_decoys)
                        del net
                        torch.cuda.empty_cache()
                    elif model == "rf_ecfp":
                        rf = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=seed, min_samples_leaf=1)
                        rf.fit(ecfp(smiles), pkd)
                        pred, pred_d = rf.predict(ecfp(test_smiles)), rf.predict(ecfp(test_decoys))
                    else:                                   # ridge_balm
                        ridge = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(ctx.embed(zero, smiles), pkd)
                        pred, pred_d = ridge.predict(ctx.embed(zero, test_smiles)), ridge.predict(ctx.embed(zero, test_decoys))
                    rho, a_decoy, a_weak = metrics(pred, test_rows, pred_d)
                    writer.writerow({"model": model, "seed": seed, "n_train": key[2], "decoys": key[3], "spearman": round(rho, 4),
                                     "auroc_decoys": round(a_decoy, 4), "auroc_weak": round(a_weak, 4), "epochs": epochs,
                                     "seconds": round(time.time() - start, 1)})
                    handle.flush()
                    done.add(key)
                    print(f"seed {seed} n {key[2]:>5} decoys {key[3]} {model:<11} rho {rho:+.2f}  AUROC vs decoys {a_decoy:.2f}  "
                          f"vs weak {a_weak:.2f}  ({epochs} epochs, {time.time() - start:.0f} s)", flush=True)
    handle.close()


if __name__ == "__main__":
    main()
