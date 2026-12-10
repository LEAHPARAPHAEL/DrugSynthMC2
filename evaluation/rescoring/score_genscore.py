"""GenScore on the GNINA poses (added 2026-12-09). Runs in `~/.cache/dsmc-benchmark/env-genscore`.

    ~/.cache/dsmc-benchmark/env-genscore/bin/python -m evaluation.rescoring.score_genscore --dir <rescoring dir>
        [--models GT_0.0_1,GT_ft_0.5_1,...] [--ligands 0-79]

For every molecule and every pose in `docked/m<i>.sdf`: the GenScore of the protein pocket (`pocket_10.0.pdb`, residues
within 10 A of the crystal inhibitor: GenScore's own pocket definition) and the pose. Higher = better binder (the score is
the summed mixture-density probability, mixed with an affinity head for the `_0.5` / `_1.0` models: the number in the
model name is the weight of the affinity term). Writes `pred_genscore.csv` (ligand, pose, model, score) and
`genscore_times.csv` (seconds per model and molecule, graph building included: everything after the model load).
"""

import argparse
import csv
import importlib.util
import os
import sys
import time

import torch

REPO = os.path.expanduser("~/.cache/dsmc-benchmark/rescoring/GenScore")
MODELS = ["GT_0.0_1", "GT_0.5_1", "GT_ft_0.5_1", "GT_ft_1.0_1", "GatedGCN_0.5_1", "GatedGCN_ft_0.5_1", "GatedGCN_ft_1.0_1"]
KW = dict(batch_size=128, dist_threhold=5.0, device="cuda" if torch.cuda.is_available() else "cpu", num_workers=0,
          num_node_featsp=41, num_node_featsl=41, num_edge_featsp=5, num_edge_featsl=10, hidden_dim0=128,
          hidden_dim=128, n_gaussians=10, dropout_rate=0.15)


def load_genscore():
    sys.path.insert(0, REPO)
    spec = importlib.util.spec_from_file_location("genscore_cli", os.path.join(REPO, "example", "genscore.py"))
    module = importlib.util.module_from_spec(spec)
    sys.argv = ["genscore"]
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--ligands", default=None, help="range such as 0-79 (default: every docked file)")
    args = parser.parse_args()
    genscore = load_genscore()
    docked = os.path.join(args.dir, "docked")
    names = sorted((f[:-4] for f in os.listdir(docked) if f.endswith(".sdf")), key=lambda n: int(n[1:]))
    if args.ligands:
        low, high = map(int, args.ligands.split("-"))
        names = [n for n in names if low <= int(n[1:]) <= high]
    pocket = os.path.join(args.dir, "pocket_10.0.pdb")
    out = open(os.path.join(args.dir, "pred_genscore.csv"), "w", newline="")
    times = open(os.path.join(args.dir, "genscore_times.csv"), "w", newline="")
    writer, time_writer = csv.writer(out), csv.writer(times)
    writer.writerow(["ligand", "pose", "model", "score"])
    time_writer.writerow(["ligand", "model", "poses", "seconds"])
    for model in args.models.split(","):
        encoder = "gt" if model.startswith("GT") else "gatedgcn"
        path = os.path.join(REPO, "trained_models", model + ".pth")
        for name in names:
            start = time.time()
            try:
                ids, preds = genscore.scoring(prot=pocket, lig=os.path.join(docked, name + ".sdf"), modpath=path,
                                              cut=10.0, gen_pocket=False, encoder=encoder, explicit_H=False,
                                              use_chirality=True, parallel=False, **KW)
            except Exception as error:
                print(model, name, "FAILED", repr(error)[:200], flush=True)
                continue
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            elapsed = time.time() - start
            for pose, score in enumerate(preds):
                writer.writerow([name, pose, model, f"{float(score):.6f}"])
            time_writer.writerow([name, model, len(preds), f"{elapsed:.3f}"])
        out.flush()
        times.flush()
        print(model, "done", flush=True)


if __name__ == "__main__":
    main()
