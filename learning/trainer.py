"""Fit the surrogate on the labelled buffer and store a new model version.

    python -m learning.trainer --config configs/campaign.yml

Reads `paths.buffer_dir`, first importing `surrogate.training_files` into it (idempotent), fits a model of
`surrogate.kind` (rf | attentivefp | chemberta) on the molecules that have the column `surrogate.target`, and saves it as the next version in
`paths.model_dir`. A fixed `holdout_fraction` of the molecules (chosen by a hash of the SMILES, so the same molecule
is always held out) is kept out of training and measures the model: Spearman, RMSE and the top-10 % enrichment.
"""

import argparse
import hashlib
import logging
import time

import numpy as np
from scipy.stats import spearmanr

from learning.baseline import SizeBaseline, heavy_atoms, reference_rows
from learning.buffer import Buffer
from learning.models import make_model
from learning.rewards import training_values
from learning.store import ModelStore
from settings.config import Config, find_config

logger = logging.getLogger(__name__)


def is_holdout(smiles, fraction):
    """True for a stable `fraction` of the molecules (hash of the SMILES, not of their position)."""
    return int(hashlib.sha1(smiles.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def evaluate(y_true, mean):
    """Spearman, RMSE and top-10 % enrichment (share of the true top 10 % among the predicted top 10 %, 0.1 = chance)."""
    if len(y_true) < 3:
        return {}
    k = max(1, len(y_true) // 10)
    true_top, pred_top = set(np.argsort(-y_true)[:k]), set(np.argsort(-mean)[:k])
    rho = spearmanr(y_true, mean)[0]
    return {"spearman": float(rho) if np.isfinite(rho) else 0.0,
            "rmse": float(np.sqrt(np.mean((y_true - mean) ** 2))),
            "top10_overlap": len(true_top & pred_top) / k}


def import_training_files(config, buffer):
    for entry in config.surrogate.training_files:
        path = config.run_path(entry["path"])
        added = buffer.import_csv(path, entry["smiles_column"], entry["value_column"], config.surrogate.target)
        logger.info(f"Imported {path}: {added} new or changed rows")


def train(config, buffer=None):
    """Fit and store a new version; returns (version, meta)."""
    sg = config.surrogate
    own = buffer is None
    buffer = buffer or Buffer(config.run_path(config.paths.buffer_dir))
    try:
        import_training_files(config, buffer)
        rows, y, weights = training_values(buffer.rows(), sg.target, config.audit)    # audited molecules: the audit label, weighing more
        smiles = [r["smiles"] for r in rows]
    finally:
        if own:
            buffer.close()
    baseline = None
    if sg.baseline == "size":                    # learn the score above what the prior's playouts reach at that size
        sizes = heavy_atoms(smiles)
        reference = reference_rows(rows, sg.baseline_min)
        index = {r["smiles"]: i for i, r in enumerate(rows)}
        picked = [index[r["smiles"]] for r in reference]
        baseline = SizeBaseline.fit(sizes[picked], y[picked], sg.baseline_window, sg.baseline_min)
        y = y - baseline(sizes)
    total = len(rows)
    if sg.window_rounds and rows:                # the newest K rounds only (counted from the newest round that has a labelled molecule)
        newest = max(r["round"] for r in rows)
        inside = np.array([r["round"] > newest - sg.window_rounds for r in rows])
        smiles, y, weights = [s for s, k in zip(smiles, inside) if k], y[inside], weights[inside]
    hold = np.array([is_holdout(s, sg.holdout_fraction) for s in smiles])
    if (~hold).sum() < sg.min_train:
        raise ValueError(f"only {int((~hold).sum())} training molecules with the column {sg.target!r} in the buffer "
                         f"(surrogate.min_train = {sg.min_train})")
    keep = ~hold
    start = time.time()
    store = ModelStore(config.run_path(config.paths.model_dir))
    previous = store.load(store.latest()) if sg.warm_start and store.latest() else None
    model = make_model(sg).fit([s for s, k in zip(smiles, keep) if k], y[keep], weights[keep], previous=previous)
    fit_seconds = time.time() - start
    held, metrics = int(hold.sum()), {}
    if held:
        mean, _, valid = model.predict([s for s, h in zip(smiles, hold) if h])
        metrics = evaluate(y[hold][valid], mean[valid])
    meta = {"run": config.run_name, "kind": sg.kind, "target": sg.target, "ensemble_size": sg.ensemble_size if sg.kind != "rf" else None,
            "n_train": int(keep.sum()), "window_rounds": sg.window_rounds, "n_labelled": total, "warm_start": bool(getattr(model, "warm_started", False)),
            "bag_sizes": getattr(model, "bag_sizes", None), "member_jobs": sg.member_jobs, "member_fraction": sg.member_fraction, "n_audited_train": int((weights[keep] != 1.0).sum()), "n_holdout": held, "fit_seconds": round(fit_seconds, 1), "metrics": metrics,
            "buffer_size": len(buffer), "baseline": baseline.to_json() if baseline else None, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    version = store.save(model, meta)
    logger.info(f"Surrogate v{version}: {meta['n_train']} molecules, fit {fit_seconds:.1f} s, holdout {metrics}")
    return version, {**meta, "version": version}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    config = Config.from_yaml(find_config(parser.parse_args().config))
    version, meta = train(config)
    print(f"surrogate version {version}: {meta['metrics']}")


if __name__ == "__main__":
    main()
