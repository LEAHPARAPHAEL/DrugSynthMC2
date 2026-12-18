"""Label the molecules of the her2_rf experiment with the campaign's oracles and compare them at equal size.

    python -m evaluation.her2_rf_label --config configs/her2_rf_label.yml

Sets: the forest-guided GNRPA molecules (`result/her2_rf/generated.csv`, `result/her2_rf_deep/generated.csv`), prior playouts (control),
a sample of the known HER2 ligands with pChEMBL >= 7 (upper reference) and, from the docking campaign's buffer (`--compare-buffer`, labelled by
the same oracle), its top molecules by `binding_consensus`. Writes `result/her2_rf_label/{labels.csv,report.md}`. Needs the GPU.
"""
import argparse
import json
import logging
import os
import random

import numpy as np
import pandas as pd

from campaign.generate import random_playouts
from learning.buffer import Buffer, canonical
from oracles.registry import make_oracles
from campaign.label import label_molecules
from search.base import setup_process
from settings.config import Config, find_config

logger = logging.getLogger(__name__)
COLUMNS = ["genscore_mean", "unidock_cnn_affinity", "unidock_affinity", "binding_consensus", "sa_score", "qed"]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="result/her2_rf_label")
    ap.add_argument("--prior", type=int, default=300)
    ap.add_argument("--known", type=int, default=150)
    ap.add_argument("--compare-buffer", default="data/buffers/her2/campaign_sample_gnrpa_vq")
    ap.add_argument("--compare-top", type=int, default=400)
    args = ap.parse_args()
    config = Config.from_yaml(find_config(args.config))
    os.makedirs(args.out, exist_ok=True)
    setup_process(config)
    rng = random.Random(0)
    sets = {}
    for name, path in (("forest GNRPA 100 playouts", "result/her2_rf/generated.csv"), ("forest GNRPA 900 playouts", "result/her2_rf_deep/generated.csv")):
        sets[name] = list(pd.read_csv(path)["smiles"])
    sets["prior playouts"], _ = random_playouts(config, args.prior)
    chembl = pd.read_csv("result/docking_audit/her2_enrichment/chembl_her2.csv")
    potent = [canonical(s) or s for s in chembl[chembl.pchembl >= 7]["smiles"]]
    sets["known ligands >= 7"] = rng.sample(potent, args.known)
    buffer = Buffer(config.run_path(config.paths.buffer_dir))
    origin = {s: {"slice": name} for name, smiles in sets.items() for s in smiles}
    label_molecules(make_oracles(config.protein, config), buffer, list(origin), 0, origin, config.oracle.consensus)
    values = {}
    for r in (json.loads(line) for line in open(os.path.join(config.run_path(config.paths.buffer_dir), "labels.jsonl"))):
        values.setdefault(r["smiles"], {}).update(r["values"])
    if os.path.exists(os.path.join(args.compare_buffer, "labels.jsonl")):
        runb = {}
        for line in open(os.path.join(args.compare_buffer, "labels.jsonl")):
            r = json.loads(line)
            runb.setdefault(r["smiles"], {}).update(r["values"])
        top = sorted((s for s in runb if "binding_consensus" in runb[s]), key=lambda s: -runb[s]["binding_consensus"])[:args.compare_top]
        sets[f"docking run B top {args.compare_top}"] = top
        values.update({s: runb[s] for s in top})
    from rdkit import Chem
    rows = []
    for name, smiles in sets.items():
        for s in dict.fromkeys(smiles):
            v = values.get(s)
            m = Chem.MolFromSmiles(s)
            if v and m is not None:
                rows.append({"set": name, "smiles": s, "heavy": m.GetNumHeavyAtoms(), **{c: v.get(c) for c in COLUMNS}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "labels.csv"), index=False)
    # equal size: bins of heavy atoms; the prior playouts' mean per bin is the reference
    df["bin"] = pd.cut(df.heavy, [0, 17, 21, 25, 29, 33, 100], labels=["<=17", "18-21", "22-25", "26-29", "30-33", "34+"])
    lines = ["# her2_rf: oracle labels at equal size\n", "Mean per set (n = labelled molecules):\n", "| set | n | heavy | GenScore | CNN aff. | Uni-Dock | consensus | SA | QED |", "|---|---|---|---|---|---|---|---|---|"]
    for name, g in df.groupby("set", sort=False):
        lines.append(f"| {name} | {len(g)} | {g.heavy.mean():.1f} | {g.genscore_mean.mean():.1f} | {g.unidock_cnn_affinity.mean():.2f} | {g.unidock_affinity.mean():.2f} | {g.binding_consensus.mean():.3f} | {g.sa_score.mean():.2f} | {g.qed.mean():.2f} |")
    ref = df[df.set == "prior playouts"].groupby("bin", observed=True)[["genscore_mean", "unidock_cnn_affinity", "unidock_affinity", "binding_consensus"]].mean()
    lines += ["\nDifference to the prior playouts of the same size (heavy-atom bins), weighted by the set's own bin counts:\n",
              "| set | GenScore | CNN aff. | Uni-Dock | consensus |", "|---|---|---|---|---|"]
    for name, g in df.groupby("set", sort=False):
        if name == "prior playouts":
            continue
        d = []
        for c in ref.columns:
            diff = g.groupby("bin", observed=True)[c].mean() - ref[c]
            w = g.groupby("bin", observed=True).size()
            ok = diff.dropna().index
            d.append((diff[ok] * w[ok]).sum() / w[ok].sum() if len(ok) else float("nan"))
        lines.append(f"| {name} | {d[0]:+.2f} | {d[1]:+.2f} | {d[2]:+.2f} | {d[3]:+.3f} |")
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
