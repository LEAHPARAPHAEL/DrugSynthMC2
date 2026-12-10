"""Dock the benchmark molecules with GNINA (added 2026-12-09): one run per molecule, poses and CNN scores in an SDF.

    python -m evaluation.rescoring.dock_gnina --dir result/docking_audit/her2_enrichment/rescoring [--exhaustiveness 8]

Box: the Vina box of the search (`box.json`) enlarged by `--margin` A on every side, or GNINA's own autobox around a reference
ligand (`--autobox_ligand`, + `--autobox_add` A). WARNING (2026-12-10): the first runs used `--margin 10`; with such a large box the CNN-ranked
first pose was outside the pocket in about half of the molecules (see CLAUDE.md), use a small margin or the autobox. GNINA, unlike Vina, rejects poses
with an atom outside the box, and a box that only just holds the crystal inhibitor made a 36-atom molecule fail every
pose (checked on molecule 0: affinity +24 with the original box, -9.8 with +10 A). Writes `docked/m<row>.sdf` (up to
`--num_modes` poses; SD properties `minimizedAffinity`, `CNNscore`, `CNNaffinity`, `CNNvariance`) and `gnina_times.csv`
(wall seconds per molecule, the whole machine being used by the run). Resumable: finished molecules are skipped.
"""

import argparse
import csv
import json
import os
import subprocess
import time

GNINA = os.path.expanduser("~/.cache/dsmc-benchmark/rescoring/gnina")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--num_modes", type=int, default=9)
    parser.add_argument("--margin", type=float, default=10.0)
    parser.add_argument("--out", default=None, help="output folder (default: --dir); ligands / receptor / box are read from --dir")
    parser.add_argument("--autobox_ligand", default=None,
                        help="a ligand file (e.g. <dir>/ref_ligand.pdb): GNINA's own box = its extent + --autobox_add A, instead of the Vina box + --margin")
    parser.add_argument("--autobox_add", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    box = json.load(open(os.path.join(args.dir, "box.json")))
    out_dir = args.out or args.dir
    os.makedirs(os.path.join(out_dir, "docked"), exist_ok=True)
    times_path = os.path.join(out_dir, "gnina_times.csv")
    done = {}
    if os.path.exists(times_path):
        done = {r["ligand"]: r for r in csv.DictReader(open(times_path))}
    ligands = sorted((f for f in os.listdir(os.path.join(args.dir, "ligands")) if f.endswith(".sdf")),
                     key=lambda f: int(f[1:-4]))
    new = not os.path.exists(times_path)
    with open(times_path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["ligand", "seconds", "returncode"])
        for name in ligands:
            out = os.path.join(out_dir, "docked", name)
            if name in done and os.path.exists(out):
                continue
            cmd = [GNINA, "--receptor", os.path.join(args.dir, "receptor.pdb"), "--ligand", os.path.join(args.dir, "ligands", name),
                   *(["--autobox_ligand", args.autobox_ligand, "--autobox_add", str(args.autobox_add)] if args.autobox_ligand else
                     [*sum(([f"--center_{a}", str(c)] for a, c in zip("xyz", box["center"])), []),
                      *sum(([f"--size_{a}", str(s + 2 * args.margin)] for a, s in zip("xyz", box["size"])), [])]),
                   "--exhaustiveness", str(args.exhaustiveness), "--num_modes", str(args.num_modes), "--seed", str(args.seed),
                   "-o", out]
            start = time.time()
            result = subprocess.run(cmd, capture_output=True, text=True)
            writer.writerow([name, f"{time.time() - start:.1f}", result.returncode])
            handle.flush()
            print(name, f"{time.time() - start:.1f}s", result.returncode, flush=True)


if __name__ == "__main__":
    main()
