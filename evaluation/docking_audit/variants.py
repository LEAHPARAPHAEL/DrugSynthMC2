"""Dock a molecule set under several receptor / box variants and measure what the search would see.

    python -m evaluation.docking_audit.variants --molecules result/surrogates/dude/molecules.csv --out result/docking_audit/dude

Variants (CPU Vina, same ligand preparation as the search; `--exhaustiveness` is the same for all so they are comparable):
  shipped        the box file of the search (`ar_box.txt`), receptor `ar_ap.pdbqt`
  centred15/22   a 15 / 22 A box centred on the steroid pocket (mean centroid of the crystal steroids carried into the frame
                 of the docked receptor), receptor `ar_ap.pdbqt`
  holo_2AM9 / holo_1E3G   the crystal structures (testosterone, R1881; prepared by `receptors.py`, which must have run
                 first) with a 20 A box centred on the pocket; 2AM9 is also the receptor of the DUD-E target `andr`
Per molecule and variant: affinity of the best mode, whether it is positive, the distance of that pose's centroid to the
pocket centre (the pose is "in the pocket" under `POCKET_RADIUS`), seconds. Resumable (rows already in the labels file are
skipped). `analyse.py` turns the labels into AUROC, size dependence and pose occupancy.
"""

import argparse
import csv
import hashlib
import logging
import multiprocessing
import os
import re
import tempfile

import numpy as np

from evaluation.docking_audit import redock as R
from evaluation.docking_audit import structures as S
from scoring import vina as V
from settings.config import Config, activate

logger = logging.getLogger(__name__)
POCKET_RADIUS = 4.0       # A: a pose whose centroid is farther from the steroid pocket centre than this is "off the pocket"
_STATE = {}


def pocket_centre(receptor_atoms) -> np.ndarray:
    centroids = []
    for _, code, resname, template in R.LIGANDS[:3]:          # the three steroids
        crystal, _, _ = S.crystal_ligand(code, resname, template, receptor_atoms)
        centroids.append(crystal.GetConformer().GetPositions().mean(0))
    return np.mean(centroids, axis=0)


def variant_table(config, receptor_atoms, work: str) -> dict:
    """variant -> (receptor PDBQT, box centre, box size, pocket centre in that receptor's frame)."""
    shipped = R.read_box(os.path.join(config.paths.proteins_dir, "ar", "ar_box.txt"))
    centre = pocket_centre(receptor_atoms)
    ap = V.receptor_path("ar")
    table = {"shipped": (ap, np.array([shipped["center_x"], shipped["center_y"], shipped["center_z"]]), shipped["size_x"], centre),
             "centred15": (ap, centre, 15.0, centre), "centred22": (ap, centre, 22.0, centre)}
    by_code = {code: (resname, template) for _, code, resname, template in R.LIGANDS}
    for code in ("2AM9", "1E3G"):
        resname, template = by_code[code]
        pdbqt = os.path.join(work, f"{code}.pdbqt")
        if os.path.exists(pdbqt):
            atoms = S.read_atoms(os.path.join(work, f"{code}.pdb"))
            own = S.crystal_ligand(code, resname, template, atoms)[0].GetConformer().GetPositions().mean(0)
            table[f"holo_{code}"] = (pdbqt, own, 20.0, own)
    return table


def pose_centroid(pdbqt: str) -> np.ndarray:
    """Centroid of the heavy atoms of the first mode of a Vina output."""
    xyz = []
    for line in open(pdbqt):
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")) and line[77:79].strip() not in ("H", "HD"):
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.mean(xyz, axis=0)


def _init(exhaustiveness, cpu):
    R.add_helpers_to_path()
    activate(Config())
    _STATE.update(exhaustiveness=exhaustiveness, cpu=cpu)


def _task(task):
    smiles, variant, receptor, centre, size, pocket = task
    try:
        with tempfile.TemporaryDirectory() as work:
            ligand = R.prepare(smiles, work)
            out = os.path.join(work, "out.pdbqt")
            seconds = R.dock(receptor, ligand, centre, size, _STATE["exhaustiveness"], 1, _STATE["cpu"], out, modes=1)
            affinity = R.affinities(out)[0]
            distance = float(np.linalg.norm(pose_centroid(out) - pocket))
        return smiles, variant, affinity, distance, round(seconds, 1)
    except Exception as error:      # a failed molecule is recorded, not fatal
        logger.warning("%s | %s failed: %s", smiles, variant, str(error)[:200])
        return smiles, variant, float("nan"), float("nan"), 0.0


def run(molecules: str, out_dir: str, variants: list, exhaustiveness: int, processes: int, cpu: int, limit):
    R.add_helpers_to_path()
    config = Config()
    activate(config)
    receptor_atoms = S.read_atoms(os.path.splitext(V.receptor_path("ar"))[0] + ".pdb")
    table = variant_table(config, receptor_atoms, os.path.join(os.path.dirname(os.path.normpath(out_dir)), "work", "receptors"))
    with open(molecules, newline="") as f:
        smiles = [row["smiles"] for row in csv.DictReader(f)][:limit]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "labels.csv")
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            done = {(r["smiles"], r["variant"]) for r in csv.DictReader(f)}
    unknown = [v for v in variants if v not in table]
    if unknown:
        raise ValueError(f"unknown variant(s) {unknown}; available: {sorted(table)} (run evaluation.docking_audit.receptors first for holo_*)")
    tasks = [(s, v, *table[v]) for v in variants for s in smiles if (s, v) not in done]
    logger.info("%d dockings to do (%d already done)", len(tasks), len(done))
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f, multiprocessing.get_context("spawn").Pool(
            processes, _init, (exhaustiveness, cpu)) as pool:
        writer = csv.writer(f)
        if new:
            writer.writerow(["smiles", "variant", "affinity", "pocket_distance", "seconds"])
        for i, row in enumerate(pool.imap_unordered(_task, tasks), 1):
            writer.writerow(row)
            f.flush()
            if i % 20 == 0:
                logger.info("%d / %d", i, len(tasks))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--molecules", required=True, help="CSV with a `smiles` column")
    parser.add_argument("--out", required=True)
    parser.add_argument("--variants", nargs="+", default=["shipped", "centred15", "centred22"])
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--cpu", type=int, default=2, help="threads per Vina process")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.molecules, args.out, args.variants, args.exhaustiveness, args.processes, args.cpu, args.limit)


if __name__ == "__main__":
    main()
