"""Pose test on HER2 crystal ligands: do Vina, Uni-Dock and GNINA put a ligand where the crystal has it? (added 2026-12-09)

    python -m evaluation.rescoring.pose_test prepare --out result/docking_audit/her2_pose_test
    python -m evaluation.rescoring.pose_test dock    --out result/docking_audit/her2_pose_test
    (env-genscore)  python -m evaluation.rescoring.score_genscore --dir <out>/<tool>  --models GT_0.0_1,GT_ft_0.5_1,GT_ft_1.0_1,GatedGCN_ft_0.5_1
    python -m evaluation.rescoring.pose_test analyse --out result/docking_audit/her2_pose_test

Setting = the search's: receptor `her2_3pp0` and its box. The crystal ligands of other HER2 kinase entries (3RCD, 7PCD, 8U8X, 7JXH)
are carried into the frame of 3PP0 by the trimmed CA superposition of `evaluation.docking_audit.structures` (cross-docking, the
harder and realistic case); 3PP0's own ligand 03Q is the self-docking control. Every ligand is rebuilt from the RCSB chemical
component (bond orders) with the stereochemistry of the crystal coordinates, neutralized, and given a RANDOM 3D conformer (RDKit
ETKDG + MMFF, seeds 1-3): the crystal conformation is never given to the tools. Tools (same box, 9 modes requested): CPU Vina
1.2.7 (exhaustiveness 32) and Uni-Dock `balance` and `detail` on the same PDBQT (obabel), GNINA (box + 10 A, exhaustiveness 8, its
CNN ordering). Reported per tool: share of runs whose first pose is within 2 A of the crystal pose (symmetry-aware heavy-atom
RMSD, no superposition), mean RMSD of the first pose, the closest of the poses, and the pose GenScore (mean of 4 models) prefers
among the tool's poses.
"""

import argparse
import csv
import json
import os
import subprocess
import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

from evaluation.docking_audit import redock as R
from evaluation.docking_audit import structures as S
from evaluation.docking_audit.validate_receptors import component_smiles
from evaluation.rescoring import dock_unidock
from evaluation.rescoring.compare import mean_models, per_pose, read

RECEPTOR_PDBQT = "data/proteins/her2/her2_structures/her2_3pp0.pdbqt"
RECEPTOR_PDB = "data/proteins/her2/her2_structures/her2_3pp0.pdb"
PROVENANCE = "data/proteins/her2/her2_structures/her2_3pp0.json"
BENCHMARK = "result/docking_audit/her2_enrichment/rescoring"      # the 3PP0 receptor.pdb / pocket_10.0.pdb of the other runs
CASES = [("3PP0", "03Q", "self-docking control"), ("3RCD", "03P", "TAK-285, 3.2 A"), ("7PCD", "70I", "covalent inhibitor (docked as the reacted ligand), 1.8 A"),
         ("8U8X", "W9N", "exon-20 YVMA mutant, 1.7 A"), ("7JXH", "VOY", "allosteric-type inhibitor, 3.3 A")]
SEEDS = (1, 2, 3)
TOOLS = ("vina_cpu", "unidock_balance", "unidock_detail", "gnina", "gnina_m4", "gnina_auto")   # gnina = Vina box + 10 A; _m4 = + 4 A; _auto = autobox around 03Q + 4 A
SUCCESS = R.SUCCESS_RMSD


def prepare(out):
    R.add_helpers_to_path()
    rec_atoms = S.read_atoms(RECEPTOR_PDB)
    provenance = json.load(open(PROVENANCE))
    inputs = os.path.join(out, "inputs")
    os.makedirs(os.path.join(inputs, "ligands"), exist_ok=True)
    os.makedirs(os.path.join(out, "crystal"), exist_ok=True)
    for name in ("receptor.pdb", "pocket_10.0.pdb"):
        link = os.path.join(inputs, name)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(BENCHMARK, name)), link)
    json.dump({"center": provenance["box"]["center"], "size": provenance["box"]["size"]}, open(os.path.join(inputs, "box.json"), "w"))
    uncharger = rdMolStandardize.Uncharger()
    rows = []
    for c, (code, resname, note) in enumerate(CASES):
        crystal, smiles, fit = S.crystal_ligand(code, resname, component_smiles(resname), rec_atoms)
        w = Chem.SDWriter(os.path.join(out, "crystal", f"{code}.sdf"))
        w.write(crystal)
        w.close()
        neutral = uncharger.uncharge(Chem.MolFromSmiles(smiles))
        for seed in SEEDS:
            k = c * len(SEEDS) + seed - 1
            mol = Chem.AddHs(neutral)
            AllChem.EmbedMolecule(mol, randomSeed=seed)
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
            Chem.MolToMolFile(mol, os.path.join(inputs, "ligands", f"m{k}.sdf"))
            rows.append({"ligand": f"m{k}", "entry": code, "resname": resname, "seed": seed, "heavy_atoms": mol.GetNumHeavyAtoms(),
                         "ca_rmsd_core": f"{fit['ca_rmsd_core']:.2f}", "note": note, "smiles": Chem.MolToSmiles(neutral)})
    with open(os.path.join(out, "cases.csv"), "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} ligand inputs in {inputs}")


def run(cmd, log):
    result = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "."})
    open(log, "w").write(result.stdout + result.stderr)
    if result.returncode != 0:
        raise SystemExit(f"{cmd[:4]} failed, see {log}")


def dock(out):
    R.add_helpers_to_path()
    inputs = os.path.join(out, "inputs")
    python = os.environ.get("PYTHON", "python")
    for mode in ("balance", "detail"):
        run([python, "-m", "evaluation.rescoring.dock_unidock", "--dir", inputs, "--out", os.path.join(out, f"unidock_{mode}"),
             "--search_mode", mode], os.path.join(out, f"unidock_{mode}.log"))
    gn = os.path.join(out, "gnina")
    os.makedirs(gn, exist_ok=True)
    for name in ("ligands", "box.json", "pocket_10.0.pdb", "receptor.pdb"):
        if not os.path.lexists(os.path.join(gn, name)):
            os.symlink(os.path.abspath(os.path.join(inputs, name)), os.path.join(gn, name))
    run([python, "-m", "evaluation.rescoring.dock_gnina", "--dir", gn], os.path.join(out, "gnina.log"))
    box = json.load(open(os.path.join(inputs, "box.json")))
    vc = os.path.join(out, "vina_cpu")
    os.makedirs(os.path.join(vc, "docked"), exist_ok=True)
    os.makedirs(os.path.join(vc, "pdbqt_out"), exist_ok=True)
    for name in ("pocket_10.0.pdb",):
        if not os.path.lexists(os.path.join(vc, name)):
            os.symlink(os.path.abspath(os.path.join(inputs, name)), os.path.join(vc, name))
    ligands = sorted(f[:-4] for f in os.listdir(os.path.join(inputs, "ligands")) if f.endswith(".sdf"))
    times = []
    for name in sorted(ligands, key=lambda n: int(n[1:])):
        pdbqt_in = os.path.join(out, "unidock_balance", "pdbqt_in", name + ".pdbqt")
        pdbqt_out = os.path.join(vc, "pdbqt_out", name + "_out.pdbqt")
        seed = SEEDS[int(name[1:]) % len(SEEDS)]
        started = time.time()
        subprocess.run(["vina", "--receptor", RECEPTOR_PDBQT, "--ligand", pdbqt_in, "--out", pdbqt_out,
                        *sum(([f"--center_{a}", str(c)] for a, c in zip("xyz", box["center"])), []),
                        *sum(([f"--size_{a}", str(s)] for a, s in zip("xyz", box["size"])), []),
                        "--exhaustiveness", "32", "--num_modes", "9", "--seed", str(seed), "--cpu", str(os.cpu_count())],
                       check=True, capture_output=True)
        times.append((name, time.time() - started))
        dock_unidock.write_sdf(os.path.join(inputs, "ligands", name + ".sdf"), pdbqt_in, dock_unidock.read_poses(pdbqt_out),
                               os.path.join(vc, "docked", name + ".sdf"))
        print(name, f"{times[-1][1]:.0f} s", flush=True)
    with open(os.path.join(vc, "vina_times.csv"), "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["ligand", "seconds"])
        w.writerows((n, f"{t:.1f}") for n, t in times)


def poses_of(tool_dir, name):
    path = os.path.join(tool_dir, "docked", name + ".sdf")
    return [m for m in Chem.SDMolSupplier(path, sanitize=False, removeHs=False) if m is not None]


def analyse(out):
    cases = read(os.path.join(out, "cases.csv"))
    crystal = {c["entry"]: next(iter(Chem.SDMolSupplier(os.path.join(out, "crystal", c["entry"] + ".sdf"), removeHs=False))) for c in cases}
    rows = []
    for tool in TOOLS:
        tool_dir = os.path.join(out, tool)
        if not os.path.isdir(os.path.join(tool_dir, "docked")):
            continue
        gs_path = os.path.join(tool_dir, "pred_genscore.csv")
        gs = mean_models(per_pose(gs_path, "model", "score"), ["GT_0.0_1", "GT_ft_0.5_1", "GT_ft_1.0_1", "GatedGCN_ft_0.5_1"]) if os.path.exists(gs_path) else {}
        for case in cases:
            k = int(case["ligand"][1:])
            rmsd = np.array([R.symmetric_rmsd(p, crystal[case["entry"]]) for p in poses_of(tool_dir, case["ligand"])])
            if not len(rmsd):
                continue
            picked = int(np.argmax(gs[k])) if k in gs and len(gs[k]) == len(rmsd) else None
            rows.append({"tool": tool, "entry": case["entry"], "seed": case["seed"], "poses": len(rmsd), "rmsd_first": rmsd[0],
                         "rmsd_closest": float(np.nanmin(rmsd)), "rmsd_genscore_pick": rmsd[picked] if picked is not None else float("nan")})
    with open(os.path.join(out, "pose_rmsd.csv"), "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def share(values):
        v = np.array(values, dtype=float)
        v = v[np.isfinite(v)]
        return f"{int((v < SUCCESS).sum())} / {len(v)}"

    lines = ["# Pose test: HER2 crystal ligands cross-docked into 3PP0", "",
             f"Success = RMSD under {SUCCESS:g} A to the crystal pose (symmetry-aware heavy-atom RMSD, no superposition). 5 entries x 3 random starting "
             "conformers = 15 runs per tool (3PP0 is self-docking). 'first pose' = the tool's own ranking (Vina / Uni-Dock: affinity; GNINA: CNN).", "",
             "| tool | first pose within 2 A | mean RMSD of first pose | closest of the poses within 2 A | mean closest RMSD | GenScore-picked pose within 2 A | mean RMSD of GenScore pick |",
             "|---|---|---|---|---|---|---|"]
    for tool in TOOLS:
        sel = [r for r in rows if r["tool"] == tool]
        if not sel:
            continue
        mean = lambda key: np.nanmean([r[key] for r in sel])
        lines.append(f"| {tool} | {share([r['rmsd_first'] for r in sel])} | {mean('rmsd_first'):.2f} | {share([r['rmsd_closest'] for r in sel])} | "
                     f"{mean('rmsd_closest'):.2f} | {share([r['rmsd_genscore_pick'] for r in sel])} | {mean('rmsd_genscore_pick'):.2f} |")
    done = [t for t in TOOLS if any(r["tool"] == t for r in rows)]
    lines += ["", "## Per entry (first pose RMSD / closest, mean of the 3 conformers)", "", "| entry | " + " | ".join(done) + " |", "|---|" + "---|" * len(done)]
    for code, _, note in CASES:
        cells = []
        for tool in done:
            sel = [r for r in rows if r["tool"] == tool and r["entry"] == code]
            cells.append(f"{np.nanmean([r['rmsd_first'] for r in sel]):.1f} / {np.nanmean([r['rmsd_closest'] for r in sel]):.1f}" if sel else "-")
        lines.append(f"| {code} ({note}) | " + " | ".join(cells) + " |")
    open(os.path.join(out, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "dock", "analyse"])
    parser.add_argument("--out", default="result/docking_audit/her2_pose_test")
    args = parser.parse_args()
    {"prepare": prepare, "dock": dock, "analyse": analyse}[args.step](args.out)


if __name__ == "__main__":
    main()
