"""Classical (non-neural) scoring functions on the poses of the campaign's docking, protein swap (2026-12-17).

The question (after `EXPERIMENTS.md` 3.24): are the scores that follow the ligand rather than the protein a property of the
NEURAL scorers (GenScore, GNINA CNN), or also of classical empirical / physics-based functions? The same molecules as
`pose_swap.py` (80 benchmark molecules; 40 prior playouts and 40 loop molecules) are docked with Uni-Dock into HER2, CDK6 and EGFR
as in the campaign, and the FIRST pose of every ligand is rescored without any search or CNN by GNINA's built-in functions:
`vina`, `vinardo`, `ad4_scoring` (AutoDock4 force-field terms) and `dkoes_scoring` (a regression fitted on PDBbind). Output
`result/docking_swap/classical/<protein>.csv`; `report` writes `classical_report.md`.

    PYTHONPATH=. PATH=<obabel on PATH> python evaluation/docking_audit/classical_scores.py run her2 cdk6 egfr
    PYTHONPATH=. python evaluation/docking_audit/classical_scores.py report
"""

import contextlib
import dataclasses
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pose_swap as P                                    # noqa: E402  (molecule subsets, config)

OUT = P.OUT
FUNCTIONS = ["vina", "vinardo", "ad4_scoring", "dkoes_scoring"]
GNINA = os.path.expanduser("~/.cache/dsmc-benchmark/rescoring/gnina")


def dock_first_poses(protein, smiles):
    """Uni-Dock poses as in the campaign; returns ({index: first pose molecule}, uni-dock affinity per index)."""
    from oracles.gnina import gnina_receptor
    from oracles.ligand_prep import prepare_ligands
    from oracles.unidock import UniDock
    from scoring.vina import receptor_path
    from settings import config as settings_config

    config = P.Config_for(protein)
    settings_config.activate(config)
    receptor = receptor_path(protein, config)
    engine = UniDock(config.oracle.unidock, config.oracle.timeout, receptor, os.path.join(config.paths.proteins_dir, protein, f"{protein}_box.txt"))
    engine.check()
    poses, affinity = {}, {}
    for start in range(0, len(smiles), config.oracle.batch_size):
        chunk = smiles[start:start + config.oracle.batch_size]
        with tempfile.TemporaryDirectory() as directory:
            ready = prepare_ligands(chunk, directory, config.oracle.conformer_seed, config.oracle.prep_workers)
            rows = [{} for _ in chunk]
            found = engine.run(directory, chunk, ready, rows, lambda name: contextlib.nullcontext())
            for i, mols in found.items():
                poses[start + i] = mols[0]
                affinity[start + i] = rows[i].get("unidock_affinity")
    return poses, affinity, gnina_receptor(receptor)


def rescore(receptor, poses, function):
    """GNINA --score_only with a built-in function and no CNN; {index: score (kcal/mol-like, lower = better)}."""
    from rdkit import Chem, RDLogger

    with tempfile.TemporaryDirectory() as directory:
        sdf, out = os.path.join(directory, "in.sdf"), os.path.join(directory, "out.sdf")
        writer = Chem.SDWriter(sdf)
        for i, mol in poses.items():
            mol = Chem.Mol(mol)
            mol.SetProp("_Name", f"l{i}")
            writer.write(mol)
        writer.close()
        cmd = [GNINA, "--receptor", receptor, "--ligand", sdf, "-o", out, "--score_only", "--scoring", function, "--cnn_scoring", "none", "--cpu", "4"]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if done.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"gnina {function} failed: {(done.stderr or done.stdout)[-300:]}")
        scores = {}
        RDLogger.DisableLog("rdApp.*")
        for mol in Chem.SDMolSupplier(out, removeHs=False, sanitize=False):
            if mol is not None and mol.HasProp("minimizedAffinity"):
                scores[int(mol.GetProp("_Name")[1:])] = float(mol.GetProp("minimizedAffinity"))
        return scores


def run(proteins):
    folder = os.path.join(OUT, "classical")
    os.makedirs(folder, exist_ok=True)
    for protein in proteins:
        path = os.path.join(folder, f"{protein}.csv")
        if os.path.exists(path):
            print("skip", protein, "(done)")
            continue
        smiles = P.molecule_list(False)
        poses, affinity, receptor = dock_first_poses(protein, smiles)
        frame = pd.DataFrame({"smiles": smiles})
        frame["unidock"] = [affinity.get(i) for i in range(len(smiles))]
        for function in FUNCTIONS:
            scores = rescore(receptor, poses, function)
            frame[function] = [scores.get(i) for i in range(len(smiles))]
        frame.to_csv(path, index=False)
        print(f"{protein}: {int(frame[FUNCTIONS].notna().all(axis=1).sum())}/{len(smiles)} scored by every function", flush=True)


def report():
    from scipy.stats import spearmanr

    mols = pd.read_csv(os.path.join(OUT, "molecules.csv")).drop_duplicates("smiles").set_index("smiles")
    folder = os.path.join(OUT, "classical")
    data = {p: pd.read_csv(os.path.join(folder, f"{p}.csv")).set_index("smiles") for p in ["her2", "cdk6", "egfr"] if os.path.exists(os.path.join(folder, f"{p}.csv"))}
    columns = ["unidock"] + FUNCTIONS
    bench = mols[mols.set.isin(["active", "decoy"])]
    y = (bench.set == "active").astype(int).values
    gen = mols[mols.set.isin(["prior", "optimised"])]
    lines = ["# Classical scoring functions on Uni-Dock poses\n",
             "First Uni-Dock pose of every ligand, rescored without search by GNINA's `vina`, `vinardo`, `ad4_scoring` and `dkoes_scoring` (no CNN); `unidock` = the Uni-Dock energy itself. "
             "Sign flipped, higher = better.\n",
             "## 1. Binders vs decoys (80 molecules): AUROC [size-removed] (potency among binders)\n",
             "| protein | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    size = bench.heavy_atoms.values.astype(float)
    for p, d in data.items():
        cells = []
        for c in columns:
            u = -d[c].reindex(bench.index).astype(float)
            if u.isna().sum() > 10:
                cells.append("n/a")
                continue
            ok = u.notna().values
            res = u.values[ok] - np.polyval(np.polyfit(size[ok], u.values[ok], 1), size[ok])
            act = ok & (y == 1)
            cells.append(f"{P.auroc(y[ok], u.values[ok]):.2f} [{P.auroc(y[ok], res):.2f}] ({spearmanr(u.values[act], bench.pchembl.values[act]).statistic:+.2f})")
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    lines.append("\n## 2. How ligand-driven is each function? Spearman of the same molecules' scores between proteins, and with heavy atoms\n")
    lines += ["| set | function | HER2 vs CDK6 | HER2 vs EGFR | CDK6 vs EGFR | heavy atoms (HER2) |", "|---|---|---|---|---|---|"]
    for name, group in (("benchmark", bench), ("prior + loop", gen)):
        for c in columns:
            u = {p: -d[c].reindex(group.index).astype(float) for p, d in data.items()}
            if "her2" not in u or "cdk6" not in u or "egfr" not in u:
                continue
            ok = u["her2"].notna() & u["cdk6"].notna() & u["egfr"].notna()
            if ok.sum() < 20:
                continue
            r = lambda a, b: spearmanr(u[a][ok], u[b][ok]).statistic
            lines.append(f"| {name} | {c} | {r('her2', 'cdk6'):.2f} | {r('her2', 'egfr'):.2f} | {r('cdk6', 'egfr'):.2f} | {spearmanr(u['her2'][ok], group.heavy_atoms[ok]).statistic:.2f} |")
    with open(os.path.join(OUT, "classical_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        run(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        print(__doc__)
