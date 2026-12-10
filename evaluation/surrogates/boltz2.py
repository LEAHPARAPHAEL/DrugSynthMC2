"""Boltz-2 affinity predictions for a molecule set (added 2026-12-08). Runs in its own environment (`env-boltz`).

    python -m evaluation.surrogates.boltz2 prepare --molecules <molecules.csv> --sequence <json {"name": seq}> --out <dir> [--msa <a3m>]
    ~/.cache/dsmc-benchmark/env-boltz/bin/boltz predict <dir>/inputs --out_dir <dir>/boltz --use_msa_server ...   (first run, builds the MSA)
    python -m evaluation.surrogates.boltz2 collect --molecules <molecules.csv> --out <dir>

Boltz-2 (Passaro et al. 2025) co-folds the protein and the ligand and has an affinity head with two outputs per ligand:
`affinity_pred_value` (log10 of the IC50 in micromolar: LOWER = stronger binder; pIC50 = 6 - value) and
`affinity_probability_binary` (probability that the ligand is a binder, 0..1; higher = more likely). `collect` writes
`<dir>/pred_boltz2.csv` (smiles, value, pic50, probability, one row per molecule that has a result).
One YAML per molecule, named `m<row>`; the protein MSA is the same for every molecule (built once, then passed with --msa).
"""

import argparse
import csv
import glob
import json
import os


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def prepare(args):
    rows = read(args.molecules)
    sequence = next(iter(json.load(open(args.sequence)).values()))
    os.makedirs(os.path.join(args.out, "inputs"), exist_ok=True)
    msa = f"      msa: {os.path.abspath(args.msa)}\n" if args.msa else ""
    for i, row in enumerate(rows):
        with open(os.path.join(args.out, "inputs", f"m{i}.yaml"), "w") as handle:
            handle.write("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: " + sequence + "\n" + msa +
                         "  - ligand:\n      id: B\n      smiles: '" + row["smiles"] + "'\nproperties:\n  - affinity:\n      binder: B\n")
    print(f"{len(rows)} inputs in {args.out}/inputs")


def collect(args):
    rows = read(args.molecules)
    out = []
    for path in glob.glob(os.path.join(args.out, "boltz", "boltz_results_inputs", "predictions", "m*", "affinity_m*.json")):
        index = int(os.path.basename(path)[len("affinity_m"):-len(".json")])
        data = json.load(open(path))
        value = data["affinity_pred_value"]
        out.append({"smiles": rows[index]["smiles"], "value": value, "pic50": 6 - value, "probability": data["affinity_probability_binary"]})
    out.sort(key=lambda r: r["smiles"])
    with open(os.path.join(args.out, "pred_boltz2.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["smiles", "value", "pic50", "probability"])
        writer.writeheader()
        writer.writerows(out)
    print(f"{len(out)} of {len(rows)} molecules have an affinity prediction")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--molecules", required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--msa")
    p.set_defaults(func=prepare)
    c = sub.add_parser("collect")
    c.add_argument("--molecules", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=collect)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
