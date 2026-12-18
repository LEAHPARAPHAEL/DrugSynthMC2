"""Does the protein-swap result (`protein_swap.py`, `EXPERIMENTS.md` 3.24) depend on the POSE GENERATOR? (2026-12-17)

Uni-Dock (`balance`, about 0.5 s per molecule) was used for the campaign's poses. This script repeats the swap with two slower, more
thorough pose generators and scores every pose set with every scorer:

  poses from    Uni-Dock (the campaign; labels of protein_swap.py)  |  GNINA docking (exhaustiveness 8, CNN-ranked poses)  |  AutoDock Vina CPU (exhaustiveness 16)
  scored by     Vina-type energy of the generator  |  GNINA CNN affinity (native for GNINA poses, rescoring `score_only` of the first pose otherwise)  |  GenScore (4 models, mean, first pose)
  consensus     min of the normalised GenScore mean (10..80) and CNN affinity (5..9), as the campaign label

Molecules (a subset, the slow tools cannot do all 580): the 80 benchmark molecules (40 HER2 binders, 40 decoys) on HER2, CDK6, EGFR and AKT1,
plus the first 40 prior playouts and 40 loop molecules of `molecules.csv` on HER2, CDK6 and EGFR. Output `result/docking_swap/<engine>/<protein>.csv`.

    PYTHONPATH=. PATH=<obabel, vina on PATH> python evaluation/docking_audit/pose_swap.py run gnina her2 cdk6 egfr akt1:bench
    ... run vina her2 cdk6 egfr akt1:bench
    ... report                                              # result/docking_swap/pose_report.md (CPU only)

`protein:bench` = the 80 benchmark molecules only. The engine `vina` is defined here (it is not a campaign oracle): one `vina` process per
ligand, 12 in parallel, one thread each, exhaustiveness 16, 9 modes, seed 0; its poses are read like Uni-Dock's. Needs the GPU alone (GenScore, CNN).
"""

import concurrent.futures
import dataclasses
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

OUT = os.environ.get("SWAP_OUT", "result/docking_swap")
CONFIG = "configs/campaign_sample_net4.yml"
VINA = os.path.expanduser("~/.cache/dsmc-benchmark/bin/vina")
VINA_EXHAUSTIVENESS = 16
SUBSET = 40                                               # prior and loop molecules per protein
BENCH_ONLY = {"akt1", "esr1", "parp1"}
COMPONENTS = {"unidock": ("genscore_mean", "unidock_cnn_affinity", "unidock_affinity"),
              "gnina": ("gnina_genscore_mean", "gnina_cnn_affinity", "gnina_affinity"),
              "vina": ("vina_genscore_mean", "vina_cnn_affinity", "vina_affinity")}    # (GenScore, CNN, Vina-type) column of each pose source


def molecule_list(bench_only):
    table = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles")
    keep = table[table.set.isin(["active", "decoy"])]
    if not bench_only:
        keep = pd.concat([keep, table[table.set == "prior"].head(SUBSET), table[table.set == "optimised"].head(SUBSET)])
    return list(keep.smiles)


class VinaCpu:
    """CPU AutoDock Vina as a pose engine of `BindingOracle` (same interface as `oracles.unidock.UniDock`)."""
    name = "Vina"
    columns = ("vina_affinity",)
    genscore_prefix = "vina_"

    def __init__(self, settings, timeout, receptor, box_file):
        from oracles.unidock import read_box

        self.settings, self.timeout, self.receptor, self.box = settings, timeout, receptor, read_box(box_file)

    @property
    def max_poses(self):
        return self.settings.num_modes

    def check(self):
        for what, path in (("vina", VINA), ("receptor", self.receptor)):
            if not os.path.exists(path):
                raise RuntimeError(f"{what} not found: {path}")

    def _dock_one(self, directory, i):
        out = os.path.join(directory, "out", f"l{i}_out.pdbqt")
        cmd = [VINA, "--receptor", self.receptor, "--ligand", os.path.join(directory, f"l{i}.pdbqt"), "--out", out,
               *sum(([f"--center_{a}", str(c)] for a, c in zip("xyz", self.box["center"])), []),
               *sum(([f"--size_{a}", str(s)] for a, s in zip("xyz", self.box["size"])), []),
               "--exhaustiveness", str(VINA_EXHAUSTIVENESS), "--num_modes", str(self.settings.num_modes), "--cpu", "1", "--seed", "0"]
        subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)

    def run(self, directory, smiles, ready, rows, timed):
        from rdkit import Chem
        from oracles.poses import poses_to_mols, read_poses

        os.makedirs(os.path.join(directory, "out"), exist_ok=True)
        with timed("docking"), concurrent.futures.ThreadPoolExecutor(12) as pool:
            list(pool.map(lambda i: self._dock_one(directory, i), ready))
        result = {}
        for i in ready:
            path = os.path.join(directory, "out", f"l{i}_out.pdbqt")
            if not os.path.exists(path):
                continue
            template = Chem.MolFromMolFile(os.path.join(directory, f"l{i}.sdf"), removeHs=False, sanitize=True)
            mols = poses_to_mols(template, os.path.join(directory, f"l{i}.pdbqt"), read_poses(path)[:self.settings.num_modes])
            if mols:
                result[i] = mols
                rows[i]["vina_affinity"] = float(mols[0].GetProp("unidock_affinity"))      # poses_to_mols names the REMARK VINA RESULT property so
        return result


def make_oracle(engine, protein):
    from oracles import binding
    from oracles.gnina import GninaRescorer
    from scoring.vina import receptor_path
    from settings import config as settings_config

    config = Config_for(protein)
    settings_config.activate(config)
    if engine == "gnina":
        return binding.BindingOracle(protein, config, "gnina", genscore=True)
    binding.ENGINES["vina"] = VinaCpu
    config.oracle.vina = config.oracle.unidock                # settings of the engine: num_modes, seed
    oracle = binding.BindingOracle(protein, config, "vina", genscore=True)
    oracle.rescorer = GninaRescorer(config.oracle.gnina, config.oracle.timeout, receptor_path(protein, config), "vina_")
    oracle.rescorer.check()
    oracle.columns += oracle.rescorer.columns
    return oracle


def Config_for(protein):
    from settings.config import Config

    return dataclasses.replace(Config.from_yaml(CONFIG), protein=protein)


def run(engine, specs):
    for spec in specs:
        protein, _, mode = spec.partition(":")
        folder = os.path.join(OUT, engine)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{protein}.csv")
        if os.path.exists(path):
            print("skip", engine, protein, "(done)")
            continue
        smiles = molecule_list(bool(mode) or protein in BENCH_ONLY)
        oracle = make_oracle(engine, protein)
        start = time.time()
        rows = oracle.label(smiles)
        oracle.close()
        frame = pd.DataFrame([{"smiles": s, **r} for s, r in zip(smiles, rows)])
        frame.to_csv(path, index=False)
        print(f"{engine} {protein}: {sum(1 for r in rows if r)}/{len(smiles)} labelled, {time.time() - start:.0f} s, seconds {dict(oracle.seconds)}", flush=True)


# ---------------------------------------------------------------- report

def auroc(y, x):
    from scipy.stats import rankdata

    r = rankdata(x)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(engine, protein):
    """Columns of the pose source `engine` on `protein`, indexed by SMILES, plus the campaign-style consensus; None if not run."""
    if engine == "unidock":
        path = os.path.join(OUT, f"{protein}.csv")
    else:
        path = os.path.join(OUT, engine, f"{protein}.csv")
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path).drop_duplicates("smiles").set_index("smiles")
    genscore, cnn, vina = COMPONENTS[engine]
    out = pd.DataFrame({"vina_type": -frame[vina], "cnn": frame[cnn], "genscore": frame[genscore]})
    out["consensus"] = np.minimum(((frame[genscore] - 10) / 70).clip(0, 1), ((frame[cnn] - 5) / 4).clip(0, 1))
    return out


def report():
    from scipy.stats import spearmanr

    mols = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles").set_index("smiles")
    engines = [e for e in ("unidock", "gnina", "vina") if load(e, "her2") is not None]
    proteins = ["her2", "cdk6", "egfr", "akt1", "esr1", "parp1"]
    scorers = ["vina_type", "cnn", "genscore", "consensus"]
    rng = np.random.default_rng(0)
    bench = mols[mols.set.isin(["active", "decoy"])]
    y = (bench.set == "active").astype(int)
    lines = ["# Pose generators in the protein swap\n",
             "Pose sources: `unidock` (campaign), `gnina` (docking, exhaustiveness 8), `vina` (CPU, exhaustiveness 16). Scorers: Vina-type energy of the generator (sign flipped), "
             "GNINA CNN affinity (native for gnina poses, rescoring for the others), GenScore mean, consensus = min of the normalised GenScore and CNN. Higher = better everywhere.\n",
             "## 1. Binders vs decoys, AUROC (80 molecules; 95 % bootstrap interval about +-0.12) and potency among the binders\n",
             "| poses | protein | " + " | ".join(f"{s} AUROC (potency)" for s in scorers) + " |", "|---|---|" + "---|" * len(scorers)]
    for e in engines:
        for p in proteins:
            d = load(e, p)
            if d is None:
                continue
            cells = []
            for s in scorers:
                u = d[s].reindex(bench.index)
                ok = u.notna()
                if ok.sum() < 40:
                    cells.append("n/a")
                    continue
                act = (y[ok] == 1).values
                pot = spearmanr(u[ok].values[act], bench.pchembl[ok].values[act]).statistic
                cells.append(f"{auroc(y[ok].values, u[ok].values):.2f} ({pot:+.2f})")
            lines.append(f"| {e} | {p} | " + " | ".join(cells) + " |")

    # 2. gain transfer on the subset
    sub = mols[mols.set.isin(["prior", "optimised"])]
    names = {"prior": sub.index[sub.set == "prior"][:SUBSET], "optimised": sub.index[sub.set == "optimised"][:SUBSET]}
    both = list(names["prior"]) + list(names["optimised"])
    size = mols.heavy_atoms.loc[both]
    edges = np.quantile(size, [1 / 3, 2 / 3])
    lines += ["\n## 2. What did the loop learn, by pose generator? (the 40 prior playouts and 40 loop molecules of every engine, same molecules everywhere)\n",
              "Size-matched mean difference loop - prior (3 heavy-atom bins), in standard deviations of the prior, per protein. The loop saw HER2 only; Uni-Dock was its pose generator.\n",
              "| poses | scorer | " + " | ".join(p for p in ["her2", "cdk6", "egfr"]) + " |", "|---|---|" + "---|---|---|"]
    for e in engines:
        for s in scorers:
            cells = []
            for p in ["her2", "cdk6", "egfr"]:
                d = load(e, p)
                if d is None:
                    cells.append("n/a")
                    continue
                v = d[s].reindex(both)
                frame = pd.DataFrame({"v": v.values, "set": ["prior"] * len(names["prior"]) + ["optimised"] * len(names["optimised"]), "bin": np.digitize(size.values, edges)}).dropna()
                gains, weights = [], []
                for _, g in frame.groupby("bin"):
                    a, b = g[g.set == "optimised"].v, g[g.set == "prior"].v
                    if len(a) >= 4 and len(b) >= 4:
                        gains.append(a.mean() - b.mean())
                        weights.append(min(len(a), len(b)))
                sd = frame[frame.set == "prior"].v.std()
                cells.append(f"{np.average(gains, weights=weights) / sd:+.2f}" if gains and sd > 0 else "n/a")
            lines.append(f"| {e} | {s} | " + " | ".join(cells) + " |")

    # 3. pose search quality
    lines += ["\n## 3. Is the Uni-Dock pose search worse? Best Vina-type energy of the same molecules (kcal/mol, lower = better)\n",
              "Mean over the molecules of the energy of the first pose; difference = engine minus Uni-Dock (negative = the slower engine finds a lower energy). "
              "GNINA's energy is the minimised Vina-type energy of its CNN-ranked first pose, so it need not be the lowest.\n",
              "| protein | set | n | Uni-Dock | GNINA | Vina CPU | GNINA - Uni-Dock | Vina - Uni-Dock | Spearman Uni-Dock with Vina CPU (GNINA) |", "|---|---|---|---|---|---|---|---|---|"]
    for p in ["her2", "cdk6", "egfr", "akt1", "esr1", "parp1"]:
        U = load("unidock", p)
        G = load("gnina", p)
        V = load("vina", p)
        for label, idx in (("benchmark", list(bench.index)), ("loop + prior subset", both)):
            if p in BENCH_ONLY and label != "benchmark":
                continue
            u = -U["vina_type"].reindex(idx) if U is not None else None
            cols = {}
            for n, d in (("g", G), ("v", V)):
                cols[n] = -d["vina_type"].reindex(idx) if d is not None else None
            ok = u.notna()
            for n in cols:
                if cols[n] is not None:
                    ok &= cols[n].notna()
            if ok.sum() < 10:
                continue
            f = lambda x: "n/a" if x is None else f"{x[ok].mean():.2f}"
            diff = lambda x: "n/a" if x is None else f"{(x[ok] - u[ok]).mean():+.2f}"
            rho = lambda x: "n/a" if x is None else f"{spearmanr(u[ok], x[ok]).statistic:.2f}"
            lines.append(f"| {p} | {label} | {int(ok.sum())} | {f(u)} | {f(cols['g'])} | {f(cols['v'])} | {diff(cols['g'])} | {diff(cols['v'])} | {rho(cols['v'])} ({rho(cols['g'])}) |")
    with open(os.path.join(OUT, "pose_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "run" and len(sys.argv) > 3 and sys.argv[2] in ("gnina", "vina"):
        run(sys.argv[2], sys.argv[3:])
    elif command == "report":
        report()
    else:
        print(__doc__)
