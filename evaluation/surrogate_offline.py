"""Phase 2 of the active-learning plan: can a cheap surrogate rank the generator's molecules the way the oracle does?

    python -m evaluation.surrogate_offline collect  --config configs/surrogate_offline.yml
    python -m evaluation.surrogate_offline evaluate --config configs/surrogate_offline.yml
    python -m evaluation.surrogate_offline export   --config configs/surrogate_offline.yml    # dataset.csv for external models
    python -m evaluation.surrogate_offline score    --config ... --name NAME --predictions pred_a.csv pred_b.csv

`collect` builds a labelled data set with the REAL oracles (no surrogate in the loop): random playouts, and the harvest
of independent NMCS searches (a different distribution, what a search actually proposes). Each molecule remembers where
it came from (`playout` or `search<i>`) in its buffer row. Labelling is resumable (a molecule already labelled is not
labelled again; the generated candidates are kept in `<output_dir>/candidates.json`).

`evaluate` is PROSPECTIVE: whole searches (and a share of the playouts) are held out, models are fitted on the rest and
judged on the held-out molecules, which is the situation of a campaign (a model chooses molecules it has not seen, from
searches it has not seen). Per target column, model kind and test set it reports the Spearman correlation, the same with
heavy-atom count removed (size dominates docking-type scores: a model that only learned size is not useful), the share
of the true top `top_fraction` found in the predicted top, the RMSE, a size-only baseline, and a learning curve. The
pass criteria (`criteria`) are given in the config BEFORE the data are looked at; the report prints PASS / FAIL per row.
Files in `output_dir`: candidates.json, report.md, summary.json.
"""

import argparse
import dataclasses
import json
import logging
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata, spearmanr

from learning.buffer import Buffer
from learning.features import featurize
from learning.models import make_model
from learning.trainer import is_holdout
from settings.config import Config, find_config, read_yaml
from utils.smiles_utils import parse_smiles

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/surrogate_offline.yml"
CRITERIA = ("spearman", "size_removed_spearman", "top_overlap", "beat_size_by")


@dataclass
class OfflineConfig:
    run_config: str = "configs/offline_her2.yml"     # a normal run config: protein, search scorers (no surrogate), oracle, surrogate, name, seed
    output_dir: str = "result/surrogate_offline/{name}"
    playouts: int = 2500                             # random playouts to label
    searches: int = 250                              # independent NMCS searches whose harvest is labelled
    search_workers: int = 8
    label_chunk: int = 500                           # molecules per labelling call (a crash loses at most one chunk)
    test_fraction: float = 0.2                       # share of the searches (whole) and of the playouts held out
    models: list = field(default_factory=lambda: ["rf", "mlp"])
    targets: dict = field(default_factory=lambda: {"genscore_mean": "higher", "unidock_affinity": "lower"})   # column -> which direction is better
    curve: list = field(default_factory=lambda: [250, 500, 1000, 2000])      # training sizes of the learning curve (the full set is added)
    top_fraction: float = 0.1
    # Pass criteria on the held-out SEARCH molecules (the playouts are reported, not judged):
    criteria: dict = field(default_factory=lambda: {"spearman": 0.5, "size_removed_spearman": 0.3, "top_overlap": 0.4, "beat_size_by": 0.1})
    seed: int = 0

    def __post_init__(self):
        if not 0 < self.test_fraction < 1 or not 0 < self.top_fraction < 0.5:
            raise ValueError("test_fraction must be in (0, 1) and top_fraction in (0, 0.5)")
        if self.playouts < 0 or self.searches < 0 or self.label_chunk < 1 or self.search_workers < 1:
            raise ValueError("playouts, searches >= 0; label_chunk, search_workers >= 1")
        for kind in self.models:
            if kind not in ("rf", "mlp"):
                raise ValueError(f"unknown model kind {kind!r}")
        for column, direction in self.targets.items():
            if direction not in ("higher", "lower"):
                raise ValueError(f"targets.{column} must be 'higher' or 'lower' (which direction is better)")
        if set(self.criteria) != set(CRITERIA):
            raise ValueError(f"criteria must have exactly the keys {list(CRITERIA)}")

    @classmethod
    def from_yaml(cls, name):
        data = read_yaml(find_config(name))
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown key(s) {unknown} in the surrogate_offline config (valid: {sorted(known)})")
        return cls(**data)


# ------------------------------------------------------------------------------------------------ statistics
def heavy_atoms(smiles):
    return np.array([m.GetNumHeavyAtoms() if (m := parse_smiles(s)) is not None else 0 for s in smiles], dtype=float)


def _rho(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def size_removed_spearman(y, pred, size):
    """Spearman between y and pred after the (rank-)linear effect of `size` is taken out of both."""
    if len(y) < 4 or np.std(size) == 0:
        return float("nan")
    ranks = [rankdata(v) for v in (y, pred, size)]
    design = np.column_stack([np.ones(len(y)), ranks[2]])
    residuals = [r - design @ np.linalg.lstsq(design, r, rcond=None)[0] for r in ranks[:2]]
    if np.std(residuals[0]) == 0 or np.std(residuals[1]) == 0:
        return float("nan")
    return float(np.corrcoef(*residuals)[0, 1])


def top_overlap(y, pred, fraction):
    """Share of the true top `fraction` found in the predicted top `fraction` (the chance level is `fraction`)."""
    k = max(1, int(len(y) * fraction))
    return len(set(np.argsort(-y)[:k]) & set(np.argsort(-pred)[:k])) / k


def metrics(y, pred, size, fraction):
    return {"n": int(len(y)), "spearman": _rho(y, pred), "size_removed_spearman": size_removed_spearman(y, pred, size),
            "top_overlap": top_overlap(y, pred, fraction) if len(y) >= 3 else float("nan"),
            "rmse": float(np.sqrt(np.mean((y - pred) ** 2))) if len(y) else float("nan")}


def verdict(row, size_row, criteria):
    """PASS when every criterion holds: the rank correlation, the size-free correlation, the top overlap, and a margin
    over the size-only baseline."""
    checks = {"spearman": row["spearman"] >= criteria["spearman"],
              "size_removed_spearman": row["size_removed_spearman"] >= criteria["size_removed_spearman"],
              "top_overlap": row["top_overlap"] >= criteria["top_overlap"],
              "beat_size_by": row["spearman"] - size_row["spearman"] >= criteria["beat_size_by"]}
    return all(checks.values()), checks


# ---------------------------------------------------------------------------------------------------- data
def group_of(source):
    """`playout` or `search<i>` from a buffer source string (`round0:playout`)."""
    return source.split(":", 1)[1] if ":" in source else source


def split(groups, test_fraction, seed):
    """Boolean mask of the molecules that belong to a held-out search. Whole searches are held out (their molecules
    resemble each other); the playouts are held out by a hash of the SMILES in `evaluate_data`."""
    names = sorted({g for g in groups if g != "playout"})
    rng = np.random.default_rng(seed)
    held = set(rng.permutation(names)[:max(1, round(len(names) * test_fraction))]) if names else set()
    return np.array([g in held for g in groups], dtype=bool)


def load(buffer, columns):
    """Records of the molecules that have every column: smiles, group, one array per column."""
    rows = [r for r in buffer.rows() if all(c in r["values"] for c in columns)]
    return ([r["smiles"] for r in rows], [group_of(r["source"]) for r in rows],
            {c: np.array([r["values"][c] for r in rows], dtype=float) for c in columns})


# ------------------------------------------------------------------------------------------------ evaluate
def fit_predict(config, kind, X_train, y_train, X_test, cfg):
    """Fit a model of `kind` with the run config's surrogate settings and predict the mean for X_test."""
    settings = dataclasses.replace(config.surrogate, kind=kind)
    return make_model(settings).fit(X_train, y_train).predict(X_test)[0]


def make_split(config, cfg, smiles, groups):
    """(X, valid, size, train, tests): fingerprints, parse mask, heavy atoms, the training mask and the two test masks
    (`held-out searches`, `held-out playouts`). The same function serves every model, also external ones."""
    X, valid = featurize(smiles, config.surrogate.radius, config.surrogate.n_bits)
    size = heavy_atoms(smiles)
    search_held = split(groups, cfg.test_fraction, cfg.seed)
    is_playout = np.array([g == "playout" for g in groups])
    playout_held = np.array([bool(p and is_holdout(s, cfg.test_fraction)) for s, p in zip(smiles, is_playout)])
    train = valid & ~search_held & ~playout_held
    return X, valid, size, train, {"held-out searches": valid & search_held, "held-out playouts": valid & playout_held}


def evaluate_data(config, cfg, smiles, groups, values):
    """The whole analysis on loaded data; returns the nested result dictionary of the report."""
    X, valid, size, train, tests = make_split(config, cfg, smiles, groups)
    is_playout = np.array([g == "playout" for g in groups])
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(np.flatnonzero(train))
    result = {"data": {"molecules": len(smiles), "playouts": int(is_playout.sum()), "search_molecules": int((~is_playout).sum()),
                       "searches": len({g for g in groups if g != "playout"}), "train": int(train.sum()),
                       **{f"test {name}": int(mask.sum()) for name, mask in tests.items()}}, "targets": {}}
    for column, direction in cfg.targets.items():
        sign = 1.0 if direction == "higher" else -1.0
        y = sign * values[column]                                           # higher = better for every metric
        # size-only baseline: the better of +size and -size on the training molecules
        flip = 1.0 if _rho(y[train], size[train]) >= 0 else -1.0
        entry = {"direction": direction, "size_baseline": {n: metrics(y[m], flip * size[m], size[m], cfg.top_fraction)
                                                           for n, m in tests.items()}, "models": {}}
        for kind in cfg.models:
            rows, curve = {}, {}
            pred_all = fit_predict(config, kind, X[train], y[train], X, cfg)
            for name, mask in tests.items():
                rows[name] = metrics(y[mask], pred_all[mask], size[mask], cfg.top_fraction)
            search_mask = tests["held-out searches"]
            for n in [c for c in cfg.curve if c < len(order)] + [len(order)]:
                subset = order[:n]
                pred = fit_predict(config, kind, X[subset], y[subset], X[search_mask], cfg)
                curve[n] = _rho(y[search_mask], pred)
            ok, checks = verdict(rows["held-out searches"], entry["size_baseline"]["held-out searches"], cfg.criteria)
            entry["models"][kind] = {"tests": rows, "curve": curve, "pass": ok, "checks": checks}
        result["targets"][column] = entry
    return result


# ------------------------------------------------------------------------- external models (export / score)
ROLES = {"train": "train", "held-out searches": "test_search", "held-out playouts": "test_playout"}


def export(config, cfg, output_dir):
    """Write `dataset.csv` (smiles, role, group, one column per target) so a model in another environment (a graph network,
    a transformer; `evaluation/surrogate_nets.py`) trains on exactly the same split."""
    import csv

    buffer = Buffer(config.run_path(config.paths.buffer_dir))
    try:
        smiles, groups, values = load(buffer, list(cfg.targets))
    finally:
        buffer.close()
    _, _, _, train, tests = make_split(config, cfg, smiles, groups)
    role = np.full(len(smiles), "", dtype=object)
    role[train] = "train"
    for name, mask in tests.items():
        role[mask] = ROLES[name]
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "dataset.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "role", "group", *cfg.targets])
        for i, s in enumerate(smiles):
            if role[i]:
                writer.writerow([s, role[i], groups[i], *(repr(float(values[c][i])) for c in cfg.targets)])
    logger.info("Wrote %s (%d molecules)", path, int((role != "").sum()))
    return path


def score_predictions(config, cfg, files, name, output_dir):
    """Judge the predictions of an external model (one CSV per seed: `smiles` and one column per target, raw units) with
    the same metrics, split and criteria as the built-in models. Several files = several seeds: every seed is a row."""
    import csv

    buffer = Buffer(config.run_path(config.paths.buffer_dir))
    try:
        smiles, groups, values = load(buffer, list(cfg.targets))
    finally:
        buffer.close()
    _, _, size, train, tests = make_split(config, cfg, smiles, groups)
    index = {s: i for i, s in enumerate(smiles)}
    result = {"name": name, "targets": {}}
    for column, direction in cfg.targets.items():
        sign = 1.0 if direction == "higher" else -1.0
        y = sign * values[column]
        flip = 1.0 if _rho(y[train], size[train]) >= 0 else -1.0
        entry = {"direction": direction, "size_baseline": {n: metrics(y[m], flip * size[m], size[m], cfg.top_fraction) for n, m in tests.items()}, "seeds": []}
        for path in files:
            pred = np.full(len(smiles), np.nan)
            for row in csv.DictReader(open(path)):
                if row["smiles"] in index and row.get(column) not in (None, ""):
                    pred[index[row["smiles"]]] = sign * float(row[column])
            rows = {}
            for tname, mask in tests.items():
                have = mask & np.isfinite(pred)
                if have.sum() < mask.sum():
                    raise ValueError(f"{path}: predictions missing for {int(mask.sum() - have.sum())} {tname} molecules ({column})")
                rows[tname] = metrics(y[mask], pred[mask], size[mask], cfg.top_fraction)
            ok, checks = verdict(rows["held-out searches"], entry["size_baseline"]["held-out searches"], cfg.criteria)
            entry["seeds"].append({"file": path, "tests": rows, "pass": ok, "checks": checks})
        result["targets"][column] = entry
    lines = [f"# External model `{name}` on the offline test", "", f"Criteria (held-out searches): {cfg.criteria}; chance top overlap {cfg.top_fraction}.", ""]
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2f}"
    for column, entry in result["targets"].items():
        lines += [f"## {column} ({entry['direction']} is better)", "", "| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |", "|---|---|---|---|---|---|---|---|"]
        for tname, row in entry["size_baseline"].items():
            lines.append(f"| size only | {tname} | {row['n']} | {f(row['spearman'])} | - | {f(row['top_overlap'])} | - | |")
        for k, seed in enumerate(entry["seeds"]):
            for tname, row in seed["tests"].items():
                mark = ("PASS" if seed["pass"] else "FAIL " + ", ".join(c for c, v in seed["checks"].items() if not v)) if tname == "held-out searches" else ""
                lines.append(f"| {name} seed {k} | {tname} | {row['n']} | {f(row['spearman'])} | {f(row['size_removed_spearman'])} | {f(row['top_overlap'])} | {row['rmse']:.2f} | {mark} |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"report_{name}.md"), "w") as handle:
        handle.write(text)
    with open(os.path.join(output_dir, f"summary_{name}.json"), "w") as handle:
        json.dump(result, handle, indent=1, default=str)
    print(text)
    return result


def report(result, cfg):
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2f}"
    d = result["data"]
    lines = ["# Offline test of the surrogate", "",
             f"{d['molecules']} labelled molecules ({d['playouts']} playouts, {d['search_molecules']} from {d['searches']} searches); "
             f"training {d['train']}, held-out searches {d['test held-out searches']}, held-out playouts {d['test held-out playouts']}.",
             f"Criteria on the held-out SEARCH molecules (fixed before looking): {cfg.criteria}. Chance level of the top overlap: {cfg.top_fraction}.",
             "The size baseline predicts with heavy-atom count alone. Test-retest of the oracle itself (GPU docking): Spearman about 0.90.", ""]
    for column, entry in result["targets"].items():
        lines += [f"## {column} ({entry['direction']} is better)", "",
                  "| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |", "|---|---|---|---|---|---|---|---|"]
        for name, row in entry["size_baseline"].items():
            lines.append(f"| size only | {name} | {row['n']} | {f(row['spearman'])} | - | {f(row['top_overlap'])} | - | |")
        for kind, model in entry["models"].items():
            for name, row in model["tests"].items():
                mark = ("PASS" if model["pass"] else "FAIL " + ", ".join(k for k, v in model["checks"].items() if not v)) if name == "held-out searches" else ""
                lines.append(f"| {kind} | {name} | {row['n']} | {f(row['spearman'])} | {f(row['size_removed_spearman'])} | "
                             f"{f(row['top_overlap'])} | {row['rmse']:.2f} | {mark} |")
        lines += ["", "Learning curve (Spearman on the held-out searches, by number of training molecules):", ""]
        for kind, model in entry["models"].items():
            lines.append(f"- {kind}: " + ", ".join(f"{n}: {f(v)}" for n, v in model["curve"].items()))
        lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ collect
def collect(config, cfg, output_dir):
    from campaign.generate import random_playouts, run_search_groups
    from campaign.label import label_molecules
    from oracles.registry import make_oracles
    from search.base import setup_process

    setup_process(config)
    path = os.path.join(output_dir, "candidates.json")
    if os.path.exists(path):
        origin = json.load(open(path))
        logger.info("Candidates of an earlier start: %d molecules (%s)", len(origin), path)
    else:
        origin = {s: {"slice": "playout"} for s in random_playouts(config, cfg.playouts)}
        groups, stats = run_search_groups(config, 1, cfg.searches, cfg.search_workers) if cfg.searches else ([], {})
        for i, group in enumerate(groups):
            for s in group:
                origin.setdefault(s, {"slice": f"search{i}"})
        logger.info("Generated %d molecules (%d playout, searches: %s)", len(origin), cfg.playouts, stats)
        os.makedirs(output_dir, exist_ok=True)
        json.dump(origin, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
    smiles = list(origin)
    buffer = Buffer(config.run_path(config.paths.buffer_dir))
    oracles = make_oracles(config.protein, config)
    try:
        for start in range(0, len(smiles), cfg.label_chunk):
            label_molecules(oracles, buffer, smiles[start:start + cfg.label_chunk], 0, origin)
            logger.info("Labelled %d of %d", min(start + cfg.label_chunk, len(smiles)), len(smiles))
    finally:
        for oracle in oracles:
            oracle.close()
        buffer.close()


def run_evaluate(config, cfg, output_dir):
    buffer = Buffer(config.run_path(config.paths.buffer_dir))
    try:
        smiles, groups, values = load(buffer, list(cfg.targets))
    finally:
        buffer.close()
    if len(smiles) < 50:
        raise ValueError(f"only {len(smiles)} labelled molecules with {list(cfg.targets)} in the buffer: run `collect` first")
    result = evaluate_data(config, cfg, smiles, groups, values)
    os.makedirs(output_dir, exist_ok=True)
    text = report(result, cfg)
    with open(os.path.join(output_dir, "report.md"), "w") as handle:
        handle.write(text)
    with open(os.path.join(output_dir, "summary.json"), "w") as handle:
        json.dump(result, handle, indent=1, default=str)
    print(text)
    return result


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["collect", "evaluate", "export", "score"])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--name", help="score: name of the external model (report_<name>.md)")
    parser.add_argument("--predictions", nargs="+", help="score: one prediction CSV per seed")
    args = parser.parse_args()
    cfg = OfflineConfig.from_yaml(args.config)
    config = Config.from_yaml(find_config(cfg.run_config))
    output_dir = config.run_path(cfg.output_dir)
    if args.action == "score":
        if not args.name or not args.predictions:
            parser.error("score needs --name and --predictions")
        score_predictions(config, cfg, args.predictions, args.name, output_dir)
    else:
        {"collect": collect, "evaluate": run_evaluate, "export": export}[args.action](config, cfg, output_dir)


if __name__ == "__main__":
    main()
