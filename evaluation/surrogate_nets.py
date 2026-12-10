"""Neural networks for the offline surrogate test, trained on the split that `evaluation.surrogate_offline export` wrote.

    python evaluation/surrogate_nets.py --dataset result/surrogate_offline/<name>/dataset.csv --model mlp|gnn|chemberta \\
        --seed 0 --out result/surrogate_offline/<name>/pred_<model>_s0.csv

A STANDALONE script (no project imports: it runs in the benchmark environments with torch, `~/.cache/dsmc-benchmark/env-genscore`
for `mlp` and `gnn` (torch_geometric), `env-balm` for `chemberta` (transformers)). The molecules with role `train` are the only
ones it learns from; 10 % of them (a hash of the SMILES) choose the epoch (early stopping); the held-out molecules are only
predicted. All targets are learned together (multi-task, standardised). The predictions go to a CSV that
`python -m evaluation.surrogate_offline score --name NAME --predictions ...` judges with the same metrics as the other models.

  mlp        a wide, deep MLP with dropout on Morgan count fingerprints (log1p), the fingerprint-model family at larger scale
  gnn        AttentiveFP (attention over atoms and bonds, 4 message-passing layers, graph-level attention readout), from scratch
  chemberta  DeepChem/ChemBERTa-77M-MTR (a pretrained SMILES transformer, cached by the BALM benchmark), fine-tuned
"""

import argparse
import copy
import csv
import hashlib
import math
import time

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")


# ------------------------------------------------------------------------------------------------ data
def read_dataset(path):
    rows = list(csv.DictReader(open(path)))
    targets = [c for c in rows[0] if c not in ("smiles", "role", "group")]
    smiles = [r["smiles"] for r in rows]
    roles = np.array([r["role"] for r in rows])
    y = np.array([[float(r[t]) for t in targets] for r in rows], dtype=np.float32)
    return smiles, roles, y, targets


def is_validation(smiles, fraction=0.1):
    return int(hashlib.sha1(smiles.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


# ------------------------------------------------------------------------------------------------ features
def fingerprints(smiles, radius=2, n_bits=2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    X = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            X[i] = gen.GetCountFingerprintAsNumPy(mol)
    return np.log1p(X)


ATOMS = [6, 7, 8, 9, 16, 17]                        # C N O F S Cl (the search's atoms); anything else -> "other"
HYBRID = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def _one_hot(value, choices):
    return [float(value == c) for c in choices] + [float(value not in choices)]


def atom_features(atom):
    return (_one_hot(atom.GetAtomicNum(), ATOMS) + _one_hot(atom.GetDegree(), [1, 2, 3, 4]) + _one_hot(atom.GetFormalCharge(), [-1, 0, 1])
            + _one_hot(atom.GetHybridization(), HYBRID) + _one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3])
            + [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() / 100.0])


def bond_features(bond):
    return _one_hot(bond.GetBondType(), BONDS) + [float(bond.GetIsConjugated()), float(bond.IsInRing())]


def graph(smiles, y_row):
    from torch_geometric.data import Data

    mol = Chem.MolFromSmiles(smiles)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edges, attrs = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b)
        edges += [[i, j], [j, i]]
        attrs += [f, f]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(attrs, dtype=torch.float) if attrs else torch.zeros((0, len(BONDS) + 3))
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor(y_row, dtype=torch.float).unsqueeze(0))


# ------------------------------------------------------------------------------------------------ models
class Mlp(torch.nn.Module):
    def __init__(self, n_in, n_out, hidden, dropout):
        super().__init__()
        layers, width = [], n_in
        for h in hidden:
            layers += [torch.nn.Linear(width, h), torch.nn.GELU(), torch.nn.Dropout(dropout)]
            width = h
        self.body = torch.nn.Sequential(*layers, torch.nn.Linear(width, n_out))

    def forward(self, x):
        return self.body(x)


class Transformer(torch.nn.Module):
    def __init__(self, name, n_out, dropout):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(name)
        self.head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(self.encoder.config.hidden_size, n_out))

    def forward(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)         # mean over the real tokens
        return self.head(pooled)


# ------------------------------------------------------------------------------------------------ training
def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    smiles, roles, y, targets = read_dataset(args.dataset)
    train_all = np.flatnonzero(roles == "train")
    val_mask = np.array([is_validation(smiles[i]) for i in train_all])
    train_idx, val_idx = train_all[~val_mask], train_all[val_mask]
    mean, std = y[train_idx].mean(0), y[train_idx].std(0) + 1e-8
    z = (y - mean) / std
    n_out = len(targets)
    print(f"{args.model}: {len(train_idx)} train, {len(val_idx)} validation, {int((roles != 'train').sum())} to predict, targets {targets}, device {device}", flush=True)

    if args.model == "mlp":
        X = torch.tensor(fingerprints(smiles)).to(device)
        zt = torch.tensor(z).to(device)
        net = Mlp(X.shape[1], n_out, args.hidden, args.dropout).to(device)
        batch = lambda idx: ((X[idx],), zt[idx])
        forward = lambda xs: net(*xs)
        chunks = lambda idx, size: [idx[k:k + size] for k in range(0, len(idx), size)]
    elif args.model == "gnn":
        from torch_geometric.data import Batch
        from torch_geometric.nn.models import AttentiveFP

        data = [graph(s, z[i]) for i, s in enumerate(smiles)]
        net = AttentiveFP(in_channels=data[0].x.shape[1], hidden_channels=args.width, out_channels=n_out,
                          edge_dim=data[0].edge_attr.shape[1], num_layers=args.layers, num_timesteps=3, dropout=args.dropout).to(device)
        batch = lambda idx: (lambda b: ((b.x, b.edge_index, b.edge_attr, b.batch), b.y))(Batch.from_data_list([data[i] for i in idx]).to(device))
        forward = lambda xs: net(*xs)
        chunks = lambda idx, size: [idx[k:k + size] for k in range(0, len(idx), size)]
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.pretrained)
        zt = torch.tensor(z)
        net = Transformer(args.pretrained, n_out, args.dropout).to(device)

        def batch(idx):
            enc = tok([smiles[i] for i in idx], padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
            return (enc["input_ids"].to(device), enc["attention_mask"].to(device).float()), zt[idx].to(device)
        forward = lambda xs: net(*xs)
        chunks = lambda idx, size: [idx[k:k + size] for k in range(0, len(idx), size)]

    print(f"parameters: {sum(p.numel() for p in net.parameters()):,}", flush=True)
    params = [{"params": [p for n, p in net.named_parameters() if not n.startswith("encoder")], "lr": args.lr},
              {"params": [p for n, p in net.named_parameters() if n.startswith("encoder")], "lr": args.lr * args.encoder_lr_factor}]
    opt = torch.optim.AdamW([g for g in params if g["params"]], weight_decay=args.weight_decay)
    loss_fn = torch.nn.SmoothL1Loss()

    def evaluate(idx):
        net.eval()
        outs = []
        with torch.no_grad():
            for part in chunks(idx, args.eval_batch):
                xs, _ = batch(part)
                outs.append(forward(xs).float().cpu())
        return torch.cat(outs).numpy()

    best, best_state, stale, start = math.inf, None, 0, time.time()
    for epoch in range(args.epochs):
        net.train()
        order = np.random.permutation(train_idx)
        total = 0.0
        for part in chunks(order, args.batch):
            xs, target = batch(part)
            opt.zero_grad()
            loss = loss_fn(forward(xs), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            total += float(loss) * len(part)
        val = float(np.mean((evaluate(val_idx) - z[val_idx]) ** 2))
        if val < best - 1e-5:
            best, best_state, stale = val, copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()}), 0
        else:
            stale += 1
        if epoch % 5 == 0 or stale == 0:
            print(f"epoch {epoch:3d} train {total / len(train_idx):.4f} validation {val:.4f} best {best:.4f} ({time.time() - start:.0f} s)", flush=True)
        if stale >= args.patience:
            break
    net.load_state_dict(best_state)
    todo = np.flatnonzero(roles != "train")
    pred = evaluate(todo) * std + mean
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", *targets])
        for i, row in zip(todo, pred):
            writer.writerow([smiles[i], *map(repr, map(float, row))])
    print(f"wrote {args.out} ({len(todo)} molecules, best validation {best:.4f}, {time.time() - start:.0f} s)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", choices=["mlp", "gnn", "chemberta"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--encoder-lr-factor", type=float, default=0.03, help="chemberta: learning rate of the pretrained encoder relative to the head")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512], help="mlp: hidden layer widths")
    p.add_argument("--width", type=int, default=256, help="gnn: hidden channels")
    p.add_argument("--layers", type=int, default=4, help="gnn: message-passing layers")
    p.add_argument("--pretrained", default="DeepChem/ChemBERTa-77M-MTR")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--cpu", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
