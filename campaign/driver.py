"""The campaign driver: rounds of generate -> label -> train, resumable at stage level.

    round 0 (only when there is no model yet): random playouts, all labelled, first model trained
    round r >= 1: independent searches scored by the surrogate -> candidates -> acquisition picks `label_per_round`
                  molecules -> the oracles label them into the buffer -> a new surrogate version is trained

WITHOUT LEARNING (no scorer of the search is `surrogate`): no round 0, no acquisition, no training. Each round runs the
searches and labels EVERY candidate (slices `result` = the molecule a search returns, `harvest` = the others);
`surrogate.target` only names the column the report averages.

Files in `campaign.state_dir`: `state.json` (the stage to run next + a fingerprint of the configuration), `round_<r>/`
(`candidates.json`, `selected.json`, `stats.json`: what a resumed stage needs), `rounds.jsonl`, `report.md`. A stage that
was interrupted is repeated (generation from scratch; labelling skips the molecules the buffer already has; a training
interrupted after the model was saved trains one more version).
"""

import dataclasses
import json
import logging
import os
import time

import numpy as np

from campaign import report
from campaign.generate import random_playouts, run_searches
from campaign.label import label_molecules
from learning.acquisition import select
from learning.buffer import Buffer
from learning.store import ModelStore
from learning.trainer import evaluate, train
from oracles.registry import make_oracles
from scoring.surrogate import SurrogateScorer
from settings.config import cpu_count

logger = logging.getLogger(__name__)

STAGES = ("generate", "label", "train")

# Search settings that only set how hard a search works. A campaign may change them between rounds (the labels and the
# models stay comparable); every round's row in the report records the width.
EFFORT_KEYS = ("width", "width_sampling", "prune_ratio", "prune_playouts", "prune_window")


def _comparable(fingerprint):
    """The fingerprint without the effort settings: what must be the same at a resume."""
    search = {k: v for k, v in fingerprint["search"].items() if k not in EFFORT_KEYS}
    return {**fingerprint, "search": search}


def _write_json(path, data):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)


def _read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


class Campaign:
    def __init__(self, config, oracles=None):
        """`oracles` replaces the configured ones (tests)."""
        if config.algorithm != "nmcs":
            raise ValueError("the campaign runs NMCS searches (algorithm: nmcs)")
        self.config, self.sg, self.cc = config, config.surrogate, config.campaign
        self.learning = "surrogate" in config.used_scorers()
        if self.sg.version is not None:
            raise ValueError("surrogate.version pins one model, but a campaign trains a new version every round: leave it null")
        self.dir = config.run_path(self.cc.state_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.oracles = oracles if oracles is not None else make_oracles(config.protein, config)
        columns = {c for o in self.oracles for c in o.columns}
        if self.sg.target not in columns:
            raise ValueError(f"surrogate.target {self.sg.target!r} is not written by any oracle of oracle.use "
                             f"(columns: {sorted(columns)})")
        self.buffer = Buffer(config.run_path(config.paths.buffer_dir))
        self.store = ModelStore(config.run_path(config.paths.model_dir))
        self.state = self._load_state()

    # ------------------------------------------------------------------------------------------- state
    def fingerprint(self):
        """What must not change between a start and its resume (not `rounds`, so a campaign can be extended; the
        `EFFORT_KEYS` are stored but ignored when comparing)."""
        campaign = dataclasses.asdict(self.cc)
        for key in ("rounds", "generation_workers"):
            campaign.pop(key)
        data = {"search": self.config.fingerprint(), "campaign": campaign, "oracles": self.config.oracle.use,
                "target": self.sg.target, "maximize": self.sg.higher_is_better, "seed": self.config.seed}
        return json.loads(json.dumps(data))

    def _load_state(self):
        state = _read_json(os.path.join(self.dir, "state.json"))
        if state is None:
            first = 0 if self.learning and self.store.latest() is None else 1
            return {"fingerprint": self.fingerprint(), "first_round": first, "round": first, "stage": "generate"}
        if _comparable(state["fingerprint"]) != _comparable(self.fingerprint()):
            raise ValueError(f"{self.dir}/state.json was written with another configuration; use another "
                             "campaign.state_dir or delete the folder to start over")
        if state["fingerprint"] != self.fingerprint():
            logger.info("Search effort settings changed since the last start (%s); the report records them per round",
                        ", ".join(EFFORT_KEYS))
        state["fingerprint"] = self.fingerprint()
        logger.info("Resuming at round %d, stage %s (state.json)", state["round"], state["stage"])
        return state

    def _advance(self, round_number, stage):
        self.state.update(round=round_number, stage=stage)
        _write_json(os.path.join(self.dir, "state.json"), self.state)

    # -------------------------------------------------------------------------------------------- rounds
    def run(self):
        logger.info("Campaign in %s: rounds %d..%d, target %s, oracles %s", self.dir, self.state["first_round"],
                    self.cc.rounds, self.sg.target, [o.name for o in self.oracles])
        try:
            for r in range(self.state["round"], self.cc.rounds + 1):
                self._round(r)
        finally:
            self.close()
        return report.read_rows(self.dir)

    def close(self):
        self.buffer.close()
        for oracle in self.oracles:
            oracle.close()

    def _round(self, r):
        folder = os.path.join(self.dir, f"round_{r:03d}")
        os.makedirs(folder, exist_ok=True)
        stats = _read_json(os.path.join(folder, "stats.json"), {"round": r, "kind": "bootstrap" if r == 0 else "search"})
        start = STAGES.index(self.state["stage"]) if self.state["round"] == r else 0
        for i in range(start, len(STAGES)):
            getattr(self, f"_{STAGES[i]}")(r, folder, stats)
            _write_json(os.path.join(folder, "stats.json"), stats)
            if i + 1 < len(STAGES):
                self._advance(r, STAGES[i + 1])
        stats["buffer_size"] = len(self.buffer)
        report.upsert_row(self.dir, stats)
        report.write_report(self.dir, report.read_rows(self.dir), self.sg.target, self.sg.higher_is_better)
        self._advance(r + 1, "generate")
        logger.info("Round %d done: %s", r, {k: v for k, v in stats.items() if not isinstance(v, dict)})

    # -------------------------------------------------------------------------------------------- stages
    def _generate(self, r, folder, stats):
        start = time.time()
        stats["model_used"] = self.store.latest()
        if r == 0:
            candidates, extra = random_playouts(self.config, self.cc.bootstrap_molecules), {}
        else:
            workers = self.cc.generation_workers or cpu_count()
            candidates, extra = run_searches(self.config, r, self.cc.molecules_per_round, workers)
        _write_json(os.path.join(folder, "candidates.json"), candidates)
        stats.update(extra, candidates=len(candidates), seconds_generate=round(time.time() - start, 1))
        if r > 0:
            stats.update(width=self.config.width, search_timeout=self.config.timeout)

    def _choose(self, r, candidates, results=0):
        """{smiles: {slice, predicted mean / std, model version}} of the molecules to label this round."""
        if not self.learning:
            return {s: {"slice": "result" if i < results else "harvest"} for i, s in enumerate(candidates)}
        if r == 0:
            return {s: {"slice": "bootstrap"} for s in candidates}
        fresh = [s for s in candidates if not self.buffer.has(s, self.sg.target)]
        scorer = SurrogateScorer(self.config.protein)
        mean, std, valid = scorer.predict(fresh)
        keep = [i for i in range(len(fresh)) if valid[i]]
        sign = 1.0 if self.sg.higher_is_better else -1.0
        utility = sign * mean[keep] - self.sg.uncertainty_penalty * std[keep]
        rng = np.random.default_rng(None if self.config.seed is None else [self.config.seed, r])
        chosen = select(utility, std[keep], dataclasses.asdict(self.cc.label_per_round), rng)
        return {fresh[keep[j]]: {"slice": name, "pred_mean": float(mean[keep[j]]), "pred_std": float(std[keep[j]]),
                                 "version": scorer.version}
                for name, indices in chosen.items() for j in indices}

    def _label(self, r, folder, stats):
        start, before = time.time(), [dict(o.seconds) for o in self.oracles]
        candidates = _read_json(os.path.join(folder, "candidates.json"))
        path = os.path.join(folder, "selected.json")
        selected = _read_json(path)
        if selected is None:
            selected = self._choose(r, candidates, stats.get("results", 0))
            _write_json(path, selected)
        results = label_molecules(self.oracles, self.buffer, list(selected), r, selected)
        target = dict(zip(*self.buffer.table(self.sg.target)[:2]))
        labelled = {s: info for s, info in selected.items() if s in target}
        stats.update(selected=len(selected), labelled=len(labelled), seconds_label=round(time.time() - start, 1),
                     label_failures=sum(v["failed"] for v in results.values()),
                     oracle_steps={f"{o.name}: {k}": round(v - b.get(k, 0.0), 1)
                                   for o, b in zip(self.oracles, before) for k, v in o.seconds.items()})
        pick = max if self.sg.higher_is_better else min
        values = {name: [target[s] for s, i in labelled.items() if i["slice"] == name] for name in ("top", "uncertain", "random")}
        stats.update(oracle_top=_mean(values["top"]), oracle_random=_mean(values["random"]),
                     oracle_best=pick(target[s] for s in labelled) if labelled else None)
        if not self.learning:
            stats.update(oracle_all=_mean([target[s] for s in labelled]),
                         oracle_results=_mean([target[s] for s, i in labelled.items() if i["slice"] == "result"]))
        if r > 0 and self.learning:                  # how well did the model that chose these molecules predict them?
            for name, members in (("all", list(labelled)), ("random", [s for s, i in labelled.items() if i["slice"] == "random"])):
                found = evaluate(np.array([target[s] for s in members]), np.array([labelled[s]["pred_mean"] for s in members])) \
                    if len(members) >= 3 else {}
                stats[f"rho_{name}"] = found.get("spearman")
                stats[f"top10_{name}"] = found.get("top10_overlap")

    def _train(self, r, folder, stats):
        if not self.learning:
            return
        start = time.time()
        version, meta = train(self.config, self.buffer)
        stats.update(version_trained=version, holdout_rho=meta["metrics"].get("spearman"), n_train=meta["n_train"],
                     seconds_train=round(time.time() - start, 1))


def _mean(values):
    return float(np.mean(values)) if values else None
