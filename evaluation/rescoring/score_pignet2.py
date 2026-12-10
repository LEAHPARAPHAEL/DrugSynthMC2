"""PIGNet2 on the GNINA poses (added 2026-12-09). Runs in `~/.cache/dsmc-benchmark/env-pignet2`.

    ~/.cache/dsmc-benchmark/env-pignet2/bin/python -m evaluation.rescoring.score_pignet2 --dir <rescoring dir> [--ligands 0-79]

The pipeline of PIGNet2's own `src/exe/predict.py` (ligand protonated at pH 7.4 with Dimorphite-DL, binding pocket = residues
with an atom within 5 A of the ligand pose, extracted with PyMOL, graph, 4-model ensemble `pda_0..3`) with two differences:
(1) the protein is not protonated with `reduce` (not installed): the pocket extraction removes hydrogens anyway
(`remove_h_in_final_save`), and (2) the installed Dimorphite-DL is 2.1 whose API differs from the one the code was
written for: a small adapter class gives it the old `DimorphiteDL(...).protonate(smiles)` interface. Writes
`pred_pignet2.csv` (ligand, pose, model, total, vdw, hbond, metal, hydrophobic, dummy: the energy terms, total =
their sum, LOWER = stronger binding) and `pignet2_times.csv` (seconds per molecule: protonation, pocket extraction,
graph building and the four networks, i.e. everything after the checkpoints are loaded).
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

REPO = Path(os.path.expanduser("~/.cache/dsmc-benchmark/rescoring/PIGNet2"))
for sub in ("src/exe", "src", "dataset/preprocess"):
    sys.path.insert(0, str(REPO / sub))

import dimorphite_dl  # noqa: E402
import torch  # noqa: E402
import torch_geometric.data as pyg_data  # noqa: E402
from omegaconf import open_dict  # noqa: E402


class _DimorphiteAdapter:
    def __init__(self, min_ph=6.4, max_ph=8.4, pka_precision=1.0, max_variants=128):
        self.args = dict(ph_min=min_ph, ph_max=max_ph, precision=pka_precision, max_variants=max_variants)

    def protonate(self, smiles):
        return dimorphite_dl.protonate_smiles(smiles, **self.args)


dimorphite_dl.DimorphiteDL = _DimorphiteAdapter

import utils  # noqa: E402  (src/exe/utils.py)
from data.data import complex_to_data  # noqa: E402
from generate_data import extract_binding_pocket, read_mols  # noqa: E402
from protonate import protonate_ligand  # noqa: E402


def poses_to_data(protein, ligand_file, conv_range, name):
    data = []
    for idx, mol in enumerate(read_mols(ligand_file)):
        key = f"{name}_{idx}"
        if mol is None:
            continue
        try:
            mol = protonate_ligand(mol)
            pocket = extract_binding_pocket(mol, protein)
            datum = None if pocket is None else complex_to_data(mol, pocket, key=key, conv_range=conv_range)
        except Exception as error:
            print(key, "FAILED", repr(error)[:150], flush=True)
            datum = None
        if datum is not None:
            data.append(datum)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--ligands", default=None, help="range such as 0-79")
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models = []
    for i in range(4):
        checkpoint = torch.load(REPO / "src" / "ckpt" / f"pda_{i}.pt", map_location=device)
        config = utils.merge_configs(checkpoint["config"], {})
        with open_dict(config):
            config.data = {"test": {"test_result_path": "unused"}}
        models.append((utils.initialize_state(device, checkpoint, config)[0], config))
    docked = os.path.join(args.dir, "docked")
    names = sorted((f[:-4] for f in os.listdir(docked) if f.endswith(".sdf")), key=lambda n: int(n[1:]))
    if args.ligands:
        low, high = map(int, args.ligands.split("-"))
        names = [n for n in names if low <= int(n[1:]) <= high]
    protein = Path(args.dir) / "receptor.pdb"
    out = open(os.path.join(args.dir, "pred_pignet2.csv"), "w", newline="")
    times = open(os.path.join(args.dir, "pignet2_times.csv"), "w", newline="")
    writer, time_writer = csv.writer(out), csv.writer(times)
    writer.writerow(["ligand", "pose", "model", "total", "vdw", "hbond", "metal", "hydrophobic", "dummy"])
    time_writer.writerow(["ligand", "poses", "seconds"])
    for name in names:
        start = time.time()
        data = poses_to_data(protein, Path(docked) / (name + ".sdf"), models[0][1].model.conv_range, name)
        if not data:
            print(name, "no pose could be prepared", flush=True)
            continue
        batch = pyg_data.Batch.from_data_list(data)
        for index, (model, config) in enumerate(models):
            model.eval()
            model.reset_log()
            with torch.no_grad():
                model.predict_step(batch.to(device))
            for key, energies in model.predictions["test"].items():
                pose = int(key.rsplit("_", 1)[1])
                writer.writerow([name, pose, f"pda_{index}", f"{sum(energies):.4f}", *[f"{e:.4f}" for e in energies]])
        time_writer.writerow([name, len(data), f"{time.time() - start:.3f}"])
        out.flush()
        times.flush()
        print(name, len(data), f"{time.time() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
