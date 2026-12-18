"""Protein swap of the campaign's docking oracle (2026-12-17): does Uni-Dock + GNINA CNN + GenScore read the PROTEIN, or mostly the ligand?

The same ligands are labelled by the campaign's own oracle chain (`oracle.use` and `oracle.consensus` of the config, default
`configs/campaign_sample_net4.yml`: Uni-Dock `balance`, GNINA CNN rescoring and GenScore on the first Uni-Dock pose) against HER2
(3PP0, the campaign's target) and against other proteins: EGFR (closest relative, a positive control), CDK6 and AKT1 (unrelated
kinases, ATP site), ESR1 and AR (nuclear receptors), PARP1 (another enzyme). The box of every protein is the one
`preprocessing.prepare_receptors` derives from its crystal ligand. Same question as `evaluation/boltz_formulas/boltz_ablate.py`
for Boltz-2 (`EXPERIMENTS.md` 3.22 / 3.23).

Molecule sets (`select`, file `molecules.csv`, column `set`):
  active / decoy   the 80 molecules of the HER2 binder / decoy benchmark (40 ChEMBL binders with pChEMBL, 40 matched kinase decoys)
  prior            prior playouts of a campaign (round 0 of a buffer: what the generator makes without any learning)
  optimised        molecules the campaign's loop produced in its LAST rounds (slice `top`: the loop's own favourites)

Commands (run from the repo root, `PYTHONPATH=.`; PATH needs `obabel`, the oracle needs the GPU: no other GPU job at the same time):
  python evaluation/docking_audit/protein_swap.py select [--buffer data/buffers/her2/campaign_sample_net4] [--n 250]
  python evaluation/docking_audit/protein_swap.py run her2 egfr cdk6 akt1 esr1 ar parp1    # one csv per protein, resumable
  python evaluation/docking_audit/protein_swap.py report
Environment variable SWAP_OUT picks the output folder (default result/docking_swap). The receptors of the control proteins come
from `python -m preprocessing.prepare_receptors --protein egfr cdk6 akt1 parp1`.
"""

import dataclasses
import json
import os
import sys
import time

import numpy as np
import pandas as pd

OUT = os.environ.get("SWAP_OUT", "result/docking_swap")
CONFIG = "configs/campaign_sample_net4.yml"
BENCHMARK = "result/docking_audit/her2_enrichment/molecules_80.csv"
COLUMNS = ["unidock_affinity", "unidock_cnn_affinity", "genscore_mean", "binding_consensus"]    # raw Vina-type (lower = better), CNN pK, GenScore, consensus
LOWER_IS_BETTER = {"unidock_affinity"}


def config_for(protein):
    from settings.config import Config

    config = Config.from_yaml(CONFIG)
    return dataclasses.replace(config, protein=protein)


def select(buffer_dir="data/buffers/her2/campaign_sample_net4", n=250, seed=0):
    from learning.buffer import Buffer
    from rdkit import Chem

    rng = np.random.default_rng(seed)
    os.makedirs(OUT, exist_ok=True)
    bench = pd.read_csv(BENCHMARK)
    frames = [pd.DataFrame({"smiles": bench.smiles, "set": np.where(bench.source == "active", "active", "decoy"),
                            "pchembl": bench.get("pchembl", np.nan), "buffer_consensus": np.nan})]
    rows = Buffer(buffer_dir).rows()
    last = max(r["round"] for r in rows)

    def pick(name, wanted):
        chosen = [r for r in rows if wanted(r) and "binding_consensus" in r["values"]]
        chosen = [chosen[i] for i in rng.permutation(len(chosen))[:n]]
        frames.append(pd.DataFrame({"smiles": [r["smiles"] for r in chosen], "set": name, "pchembl": np.nan,
                                    "buffer_consensus": [r["values"]["binding_consensus"] for r in chosen]}))

    pick("prior", lambda r: r["round"] == 0)
    pick("optimised", lambda r: r["round"] > last - 3 and r["source"].endswith(":top"))
    table = pd.concat(frames, ignore_index=True)
    table["heavy_atoms"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in table.smiles]
    table.to_csv(os.path.join(OUT, "molecules.csv"), index=False)
    print(table.groupby("set").heavy_atoms.agg(["size", "mean"]).round(1))


def run(proteins):
    from oracles.registry import make_oracles
    from campaign.label import label_molecules
    from learning.buffer import Buffer
    from settings import config as settings_config
    from learning.rewards import consensus_value
    import tempfile

    table = pd.read_csv(os.path.join(OUT, "molecules.csv"))
    smiles = list(dict.fromkeys(table.smiles))
    for protein in proteins:
        path = os.path.join(OUT, f"{protein}.csv")
        if os.path.exists(path):
            print("skip", protein, "(done)")
            continue
        config = config_for(protein)
        settings_config.activate(config)
        oracles = make_oracles(protein, config)
        start = time.time()
        with tempfile.TemporaryDirectory() as scratch:
            buffer = Buffer(scratch)
            label_molecules([o for o in oracles if o.__class__.__name__ == "BindingOracle"], buffer, smiles, 0, {}, config.oracle.consensus)
            rows = []
            for s in smiles:
                values = buffer.row(s)
                rows.append({"smiles": s, **{c: (values["values"].get(c) if values else None) for c in COLUMNS}})
            buffer.close()
        for o in oracles:
            o.close()
        frame = pd.DataFrame(rows)
        frame.to_csv(path, index=False)
        print(f"{protein}: {frame.binding_consensus.notna().sum()}/{len(frame)} labelled, {time.time() - start:.0f} s", flush=True)


def auroc(y, x):
    from scipy.stats import rankdata

    ranks = rankdata(x)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def residual(x, size):
    """x with the linear effect of the heavy-atom count removed."""
    coefficient = np.polyfit(size, x, 1)
    return x - np.polyval(coefficient, size)


def report():
    from scipy.stats import spearmanr

    table = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles").set_index("smiles")
    files = {f[:-4]: pd.read_csv(os.path.join(OUT, f)).set_index("smiles") for f in sorted(os.listdir(OUT)) if f.endswith(".csv") and f != "molecules.csv"}
    proteins = ["her2"] + [p for p in files if p != "her2"] if "her2" in files else list(files)
    rng = np.random.default_rng(0)
    lines = ["# Protein swap of the docking oracle\n",
             f"Oracle chain of `{CONFIG}`; columns: Uni-Dock Vina-type affinity (sign flipped so higher = better), GNINA CNN affinity on the Uni-Dock pose, GenScore mean, consensus = min of the two normalised components. "
             "All values below are utilities (higher = better).\n"]

    def utility(frame, column):
        v = frame[column].astype(float)
        return -v if column in LOWER_IS_BETTER else v

    bench = table[table.set.isin(["active", "decoy"])]
    lines += ["## 1. Binders vs decoys of the HER2 benchmark (80 molecules)\n",
              "AUROC (95 % bootstrap), AUROC after removing the linear effect of heavy atoms, potency = Spearman with pChEMBL among the 40 binders. Heavy-atom count alone is the control.\n",
              "| protein | scorer | n | AUROC | interval | size removed | potency (binders) | mean binders | mean decoys |", "|---|---|---|---|---|---|---|---|---|"]
    y_all = (bench.set == "active").astype(int)
    size = bench.heavy_atoms.values.astype(float)
    lines.append(f"| (none) | heavy atoms | 80 | {auroc(y_all.values, size):.2f} | | | {spearmanr(size[y_all.values == 1], bench.pchembl[y_all.values == 1]).statistic:.2f} | | |")
    for p in proteins:
        for c in COLUMNS:
            u = utility(files[p], c).reindex(bench.index).dropna()
            if len(u) < 20:
                continue
            y = y_all.loc[u.index].values
            s = bench.heavy_atoms.loc[u.index].values.astype(float)
            boot = []
            for _ in range(500):
                i = rng.integers(0, len(u), len(u))
                if y[i].min() != y[i].max():
                    boot.append(auroc(y[i], u.values[i]))
            act = (y == 1)
            pot = spearmanr(u.values[act], bench.pchembl.loc[u.index].values[act]).statistic
            lines.append(f"| {p} | {c} | {len(u)} | {auroc(y, u.values):.2f} | [{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}] | "
                         f"{auroc(y, residual(u.values, s)):.2f} | {pot:.2f} | {u.values[act].mean():.2f} | {u.values[~act].mean():.2f} |")

    for name, label in [("prior", "prior playouts"), ("optimised", "molecules of the loop's last rounds")]:
        group = table[table.set == name]
        if group.empty:
            continue
        lines += [f"\n## 2{'a' if name == 'prior' else 'b'}. Generated molecules, {label} (n = {len(group)}): agreement with the same oracle on HER2\n",
                  "Spearman of the score against the protein with the HER2 score (a high value = the scorer ranks these molecules the same way whatever the protein, i.e. a ligand property); "
                  "`size` = Spearman of the score with heavy atoms.\n",
                  "| protein | scorer | n | Spearman with HER2 | size removed | Spearman with heavy atoms |", "|---|---|---|---|---|---|"]
        for p in proteins:
            for c in COLUMNS:
                u = utility(files[p], c).reindex(group.index)
                ref = utility(files["her2"], c).reindex(group.index) if "her2" in files else None
                ok = u.notna() & (ref.notna() if ref is not None else True)
                if ok.sum() < 20:
                    continue
                size = group.heavy_atoms[ok].values.astype(float)
                rho_h = "" if p == "her2" or ref is None else f"{spearmanr(u[ok], ref[ok]).statistic:.2f}"
                rho_r = "" if p == "her2" or ref is None else f"{spearmanr(residual(u[ok].values, size), residual(ref[ok].values, size)).statistic:.2f}"
                lines.append(f"| {p} | {c} | {int(ok.sum())} | {rho_h} | {rho_r} | {spearmanr(u[ok], size).statistic:.2f} |")

    both = table[table.set.isin(["prior", "optimised"])]
    if {"prior", "optimised"} <= set(both.set):
        lines += ["\n## 3. What did the loop learn? Optimised molecules against prior playouts, on every protein\n",
                  "Mean utility difference optimised - prior, after matching heavy atoms (the optimised molecules are compared with the prior molecules of the same size, "
                  "5 bins of heavy atoms), in units of the prior's standard deviation. The loop trained on HER2 only: a gain on an unrelated protein is a protein-independent ligand property.\n",
                  "| protein | scorer | gain (size matched) | gain / sd of prior | raw gain |", "|---|---|---|---|---|"]
        edges = np.quantile(both.heavy_atoms, np.linspace(0, 1, 6)[1:-1])
        for p in proteins:
            for c in COLUMNS:
                u = utility(files[p], c).reindex(both.index)
                d = pd.DataFrame({"u": u, "set": both.set, "bin": np.digitize(both.heavy_atoms, edges)}).dropna()
                gains, weights = [], []
                for _, g in d.groupby("bin"):
                    a, b = g[g.set == "optimised"].u, g[g.set == "prior"].u
                    if len(a) >= 5 and len(b) >= 5:
                        gains.append(a.mean() - b.mean())
                        weights.append(min(len(a), len(b)))
                if not gains:
                    continue
                sd = d[d.set == "prior"].u.std()
                gain = np.average(gains, weights=weights)
                raw = d[d.set == "optimised"].u.mean() - d[d.set == "prior"].u.mean()
                lines.append(f"| {p} | {c} | {gain:+.3f} | {gain / sd:+.2f} | {raw:+.3f} |")
        # retest of the buffer label of the same oracle on HER2
        if "her2" in files and both.buffer_consensus.notna().any():
            r = files["her2"].binding_consensus.reindex(both.index)
            ok = r.notna() & both.buffer_consensus.notna()
            lines.append(f"\nTest-retest on HER2: Spearman of the buffer's `binding_consensus` with today's rerun = {spearmanr(r[ok], both.buffer_consensus[ok]).statistic:.2f} (n = {int(ok.sum())}); "
                         "no protein can agree with HER2 better than this.")
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "select":
        args = sys.argv[2:]
        kwargs = {}
        if "--buffer" in args:
            kwargs["buffer_dir"] = args[args.index("--buffer") + 1]
        if "--n" in args:
            kwargs["n"] = int(args[args.index("--n") + 1])
        select(**kwargs)
    elif command == "run":
        run(sys.argv[2:])
    elif command == "report":
        report()
    else:
        print(__doc__)
