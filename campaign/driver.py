"""The campaign driver: rounds of generate -> label -> train, resumable at stage level.

    round 0 (only when there is no model yet): random playouts, all labelled, first model trained
    round r >= 1: independent searches scored by the surrogate -> candidates -> acquisition picks `label_per_round`
                  molecules -> the oracles label them into the buffer -> a new surrogate version is trained

WITH `audit.oracle` (Boltz-2): a stage `audit` between labelling and training relabels the `audit.top` best molecules of the
round (by the target) and `audit.random` random ones with the slow oracle; in every fit those molecules train with the audit
label (mapped onto the target's scale) and weigh `audit.weight` (`learning/rewards.py`). The audit choice is stored in
`round_<r>/audit.json`; a resumed stage skips molecules that already have the audit column.

WITHOUT A SURROGATE (no scorer of the search is `surrogate`): no acquisition and no model. Each round runs the searches and
labels EVERY candidate (slices `result` = the molecule a search returns, `harvest` = the others); `surrogate.target` only
names the column the report averages. With neither a surrogate nor `policy.use` there is no round 0 and no training either.

WITH `policy.use` (GNRPA searches on the graph generator): the searches record the moves that built their molecules, the
moves travel with the candidates (`sequences.json`) into the buffer rows (`meta["sequence"]`), and after the labelling stage
the persistent search policy is refitted from the buffer (`learning/policy_fit.py`) and stored as a new version
(`paths.policy_dir`); the next round's searches start from it. Round 0 (random playouts, labelled) also records sequences,
so a first policy can be fitted before the first search round.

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
from campaign.generate import random_playouts, run_sample, run_searches
from campaign.label import label_molecules
from learning.acquisition import select
from learning.buffer import Buffer
from learning.policy_fit import fit_policy, gain_over_reference
from learning.baseline import SizeBaseline, heavy_atoms
from learning.diversity import set_diversity
from learning.netpolicy import attach_outcomes, head_names, initial_model, load_net, load_samples, pretrain_samples, reference_outcome_means
from learning.netpolicy import train as train_net
from learning.store import ModelStore
from learning.trainer import evaluate, train
from oracles.registry import make_oracle, make_oracles
from scipy.stats import spearmanr

from scoring.registry import ScorerContext, make_scorer
from scoring.surrogate import SurrogateScorer
from settings.config import CONSENSUS_COLUMN, POLICY_PRODUCT, cpu_count

logger = logging.getLogger(__name__)

STAGES = ("generate", "label", "audit", "train")

# Search settings that only set how hard a search works. A campaign may change them between rounds (the labels and the
# models stay comparable); every round's row in the report records the width.
EFFORT_KEYS = ("width", "width_sampling", "prune_ratio", "prune_playouts", "prune_window")
PUCT_EFFORT_KEYS = ("simulations", "batch")                  # same for the `puct` section


def _comparable(fingerprint):
    """The fingerprint without the effort settings: what must be the same at a resume."""
    search = {k: v for k, v in fingerprint["search"].items() if k not in EFFORT_KEYS}
    if isinstance(search.get("puct"), dict):
        search["puct"] = {k: v for k, v in search["puct"].items() if k not in PUCT_EFFORT_KEYS}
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
    def __init__(self, config, oracles=None, audit_oracle=None):
        """`oracles` / `audit_oracle` replace the configured ones (tests)."""
        if config.algorithm not in ("nmcs", "gnrpa", "puct", "sample"):
            raise ValueError("the campaign runs NMCS, GNRPA or PUCT searches or batch sampling (algorithm: nmcs | gnrpa | puct | sample)")
        self.config, self.sg, self.cc = config, config.surrogate, config.campaign
        self.surrogate_used = "surrogate" in config.used_scorers()
        self.policy_used = config.policy.use
        self.net_used = config.net.use                                   # PUCT's policy/value network: trained from the searches' own samples
        self.net_label_used = "net_label" in config.used_scorers()       # one network for unfinished AND finished molecules (net.outcome: oracle)
        self.learning = self.surrogate_used or self.policy_used or self.net_label_used     # something is trained: there is a round 0
        if self.sg.version is not None:
            raise ValueError("surrogate.version pins one model, but a campaign trains a new version every round: leave it null")
        self.dir = config.run_path(self.cc.state_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.oracles = oracles if oracles is not None else make_oracles(config.protein, config)
        columns = {c for o in self.oracles for c in o.columns}
        consensus = config.oracle.consensus
        if consensus.used:
            missing = {e["column"] for e in consensus.components} - columns
            if missing:
                raise ValueError(f"oracle.consensus needs the columns {sorted(missing)}, which no oracle of oracle.use writes")
            columns.add(CONSENSUS_COLUMN)
        if self.sg.target not in columns:
            raise ValueError(f"surrogate.target {self.sg.target!r} is not written by any oracle of oracle.use "
                             f"(columns: {sorted(columns)})")
        self.audit = config.audit
        self.audit_oracle = audit_oracle if audit_oracle is not None else (
            make_oracle(self.audit.oracle, config.protein, config) if self.audit.used else None)
        if self.audit_oracle is not None and self.audit.column not in self.audit_oracle.columns:
            raise ValueError(f"audit.column {self.audit.column!r} is not written by the audit oracle "
                             f"(columns: {sorted(self.audit_oracle.columns)})")
        self.buffer = Buffer(config.run_path(config.paths.buffer_dir))
        self.store = ModelStore(config.run_path(config.paths.model_dir))
        self.policy_dir = config.run_path(config.paths.policy_dir)
        self.policy_store = ModelStore(self.policy_dir)
        self.net_dir = config.run_path(config.paths.net_dir)
        self.net_store = ModelStore(self.net_dir)
        if self.net_label_used and self.net_store.latest() is None:      # the one network starts untrained: round 1 is self-play with the prior
            self.net_store.save(initial_model(config), {"untrained": True, "heads": head_names(config), "outcome": "oracle", "run": config.run_name})
        needed = ({c[0] for c in config.policy_components()} if config.policy_target() == POLICY_PRODUCT
                  else {config.policy_target()})
        if self.policy_used and not needed <= columns:
            raise ValueError(f"policy target {config.policy_target()!r} needs the columns {sorted(needed - columns)}, which no oracle "
                             f"of oracle.use writes (columns: {sorted(columns)})")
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
        if self.audit.used:                      # only when used: campaigns that never had a second tier still resume
            data["audit"] = dataclasses.asdict(self.audit)
        return json.loads(json.dumps(data))

    def _load_state(self):
        state = _read_json(os.path.join(self.dir, "state.json"))
        if state is None:
            first = 0 if self._untrained() else 1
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

    def _untrained(self):
        """True when something that the searches use is still to be trained: round 0 (random playouts) comes first."""
        if self.net_label_used:                      # nothing is trained in round 0: its playouts are only the reference of `gain vs prior`
            return self.cc.bootstrap_molecules > 0
        return ((self.surrogate_used and self.store.latest() is None)
                or (self.policy_used and self.policy_store.latest() is None))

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
        for oracle in self.oracles + ([self.audit_oracle] if self.audit_oracle is not None else []):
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
        if self.policy_used:
            stats["policy_used"] = self.policy_store.latest()
        if self.net_used:
            stats["net_used"] = self.net_store.latest()
        if r == 0:
            (candidates, sequences), extra = random_playouts(self.config, self.cc.bootstrap_molecules), {}
        elif self.config.algorithm == "sample":
            workers = self.cc.generation_workers or cpu_count()
            candidates, sequences, behaviour, extra = run_sample(self.config, r, workers)
            _write_json(os.path.join(folder, "behaviour.json"), behaviour)     # log p of each molecule's moves (sampling policy, prior)
        else:
            workers = self.cc.generation_workers or cpu_count()
            candidates, sequences, extra = run_searches(self.config, r, self.cc.molecules_per_round, workers)
        _write_json(os.path.join(folder, "candidates.json"), candidates)
        if self.policy_used or self.net_used:
            _write_json(os.path.join(folder, "sequences.json"), sequences)
        stats.update(extra, candidates=len(candidates), seconds_generate=round(time.time() - start, 1))
        if r > 0 and self.config.algorithm != "sample":
            stats.update(width=self.config.width, search_timeout=self.config.timeout)

    def _choose(self, r, candidates, results=0):
        """{smiles: {slice, predicted mean / std, model version}} of the molecules to label this round."""
        if r == 0:
            return {s: {"slice": "bootstrap"} for s in candidates}
        if self.config.algorithm == "sample":
            return self._choose_from_pool(r, candidates, results)
        if self.net_label_used:                      # the oracle labels the final molecule of every episode: the value target of its positions
            return {s: {"slice": "result"} for s in candidates[:results]}
        if not self.surrogate_used:
            return {s: {"slice": "result" if i < results else "harvest"} for i, s in enumerate(candidates)}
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

    def _choose_from_pool(self, r, candidates, shortlisted):
        """`algorithm: sample`: `candidates` = the shortlist (best reward first, `shortlisted` of them) then random molecules of the pool.
        `top` = the best unlabelled of the shortlist, `uncertain` = the shortlist's rest with the largest surrogate spread, `random` = the
        pool's random molecules (the unbiased test of the model). The surrogate's prediction goes with every molecule (prospective rho)."""
        budget = self.cc.label_per_round
        todo = lambda names: [s for s in names if not self.buffer.has(s, self.sg.target)]       # noqa: E731
        shortlist, tail = todo(candidates[:shortlisted]), todo(candidates[shortlisted:])
        chosen = {"top": shortlist[:budget.top], "random": tail[:budget.random]}
        rest = shortlist[budget.top:]
        scorer = SurrogateScorer(self.config.protein) if self.surrogate_used else None
        if scorer is not None and budget.uncertain and rest:
            _, std, valid = scorer.predict(rest)
            order = sorted((i for i in range(len(rest)) if valid[i]), key=lambda i: -std[i])
            chosen["uncertain"] = [rest[i] for i in order[:budget.uncertain]]
        selected = {s: {"slice": name} for name, members in chosen.items() for s in members}
        if scorer is not None and selected:
            mean, std, valid = scorer.predict(list(selected))
            for i, s in enumerate(list(selected)):
                if valid[i]:
                    selected[s].update(pred_mean=float(mean[i]), pred_std=float(std[i]), version=scorer.version)
        return selected

    def _label(self, r, folder, stats):
        start, before = time.time(), [dict(o.seconds) for o in self.oracles]
        candidates = _read_json(os.path.join(folder, "candidates.json"))
        path = os.path.join(folder, "selected.json")
        selected = _read_json(path)
        if selected is None:
            selected = self._choose(r, candidates, stats.get("results", 0))
            _write_json(path, selected)
        sequences = _read_json(os.path.join(folder, "sequences.json"), {})    # the moves travel into the buffer rows (meta)
        behaviour = _read_json(os.path.join(folder, "behaviour.json"), {})    # so do the log-probabilities of the sampling policy / the prior
        origin = {s: ({**info, "sequence": sequences[s]} if s in sequences else info) for s, info in selected.items()}
        for s, (logp, logp0) in ((s, behaviour[s]) for s in origin if s in behaviour):
            origin[s] = {**origin[s], "logp": logp, "logp0": logp0}
        results = label_molecules(self.oracles, self.buffer, list(selected), r, origin, self.config.oracle.consensus)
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
        if not self.surrogate_used:
            stats.update(oracle_all=_mean([target[s] for s in labelled]),
                         oracle_results=_mean([target[s] for s, i in labelled.items() if i["slice"] == "result"]))
        if r > 0 and self.learning:                  # better than the prior's own playouts of the same size?
            for name in (None, "top", "result"):
                members = [s for s, i in labelled.items() if name is None or i["slice"] == name]
                stats[f"gain_{name or 'all'}"] = gain_over_reference(self.buffer, self.sg.target, self.sg.higher_is_better, members,
                                                                     self.config.policy.size_window)
        self._diversity(r, labelled, target, stats)
        if r > 0 and self.surrogate_used:            # how well did the model that chose these molecules predict them?
            for name, members in (("all", list(labelled)), ("random", [s for s, i in labelled.items() if i["slice"] == "random"])):
                found = evaluate(self._as_predicted(members, target, labelled), np.array([labelled[s]["pred_mean"] for s in members])) \
                    if len(members) >= 3 else {}
                stats[f"rho_{name}"] = found.get("spearman")
                stats[f"top10_{name}"] = found.get("top10_overlap")

    def _diversity(self, r, labelled, target, stats, top_fraction=0.2):
        """Diversity of the round's labelled molecules and of its best fifth (by the target), novelty against the molecules of earlier
        rounds, and the share of the searches that ended in a molecule no other search of the round ended in (`div_*` stats)."""
        members = list(labelled)
        if len(members) < 3:
            return
        seed = 0 if self.config.seed is None else self.config.seed
        earlier = [row["smiles"] for row in self.buffer.rows() if row["round"] < r]
        found = set_diversity(members, seed=seed + r, reference=earlier)
        sign = 1.0 if self.sg.higher_is_better else -1.0
        best = sorted(members, key=lambda s: -sign * target[s])[:max(3, int(len(members) * top_fraction))]
        top = set_diversity(best, seed=seed + r)
        stats.update(div_internal=found.get("internal"), div_nn=found.get("nn"), div_scaffolds=found.get("scaffolds"),
                     div_novelty=found.get("novelty"), div_top_internal=top.get("internal"), div_top_scaffolds=top.get("scaffolds"),
                     div_top_scaffold_share=top.get("top_scaffold_share"))
        if self.config.algorithm == "sample":                  # distinct molecules per playout of the pool
            if r > 0 and stats.get("playouts"):
                stats["div_distinct"] = stats["distinct"] / stats["playouts"]
            return
        episodes = stats.get("searches", 0) - stats.get("searches_failed", 0)
        if r > 0 and episodes > 0 and stats.get("results"):
            stats["div_distinct"] = stats["results"] / episodes

    def _as_predicted(self, members, target, labelled):
        """The labels of `members` on the scale their model predicted: minus the size baseline when it was trained with one."""
        values = np.array([target[s] for s in members])
        baseline = self.store.meta(labelled[members[0]]["version"]).get("baseline")
        return values - SizeBaseline.from_json(baseline)(heavy_atoms(members)) if baseline else values

    def _audit(self, r, folder, stats):
        """The slow oracle relabels the round's best molecules (and a random few); see `AuditConfig`."""
        if self.audit_oracle is None or r < self.audit.first_round:
            return
        start = time.time()
        path = os.path.join(folder, "audit.json")
        chosen = _read_json(path)
        if chosen is None:
            chosen = self._audit_choice(r, _read_json(os.path.join(folder, "selected.json"), {}))
            _write_json(path, chosen)
        origin = {s: {"audit_slice": name, "audit_round": r} for s, name in chosen.items()}
        results = label_molecules([self.audit_oracle], self.buffer, list(chosen), r, origin)
        column, target = self.audit.column, self.sg.target
        pairs = [(row["values"][target], row["values"][column]) for row in self.buffer.rows()
                 if target in row["values"] and column in row["values"]]
        mean = lambda name: _mean([self.buffer.row(s)["values"][column] for s, n in chosen.items()
                                   if n == name and self.buffer.has(s, column)])
        stats.update(audit_chosen=len(chosen), audit_failed=results[self.audit_oracle.name]["failed"],
                     audit_total=len(pairs), audit_top=mean("top"), audit_random=mean("random"),
                     seconds_audit=round(time.time() - start, 1))
        if len(pairs) >= 5:                      # tier 1 against the audit label over every audited molecule so far
            rho = spearmanr(*zip(*pairs))[0]
            stats["audit_rho"] = float(rho) if np.isfinite(rho) else None

    def _audit_choice(self, r, selected):
        """{smiles: "top" | "random"}: among the molecules labelled this round that have no audit label yet, the `top` best by
        the target and `random` more at random."""
        column, target = self.audit.column, self.sg.target
        candidates = [(row["values"][target], row["smiles"]) for s in selected if (row := self.buffer.row(s)) is not None
                      and target in row["values"] and column not in row["values"]]
        candidates.sort(reverse=self.sg.higher_is_better)
        chosen = {s: "top" for _, s in candidates[:self.audit.top]}
        rest = [s for _, s in candidates[self.audit.top:]]
        rng = np.random.default_rng(None if self.config.seed is None else [self.config.seed, r, 1])
        for i in rng.permutation(len(rest))[:self.audit.random]:
            chosen[rest[i]] = "random"
        return chosen

    def _train(self, r, folder, stats):
        if self.surrogate_used:
            start = time.time()
            version, meta = train(self.config, self.buffer)
            stats.update(version_trained=version, holdout_rho=meta["metrics"].get("spearman"), n_train=meta["n_train"],
                         n_audited_train=meta["n_audited_train"],
                         seconds_train=round(time.time() - start, 1))
        if self.policy_used:
            start = time.time()
            policy, meta = fit_policy(self.config, self.buffer, self.policy_dir)
            if policy is None:
                logger.info("No new search policy: %s", meta["reason"])
                stats["policy_skipped"] = meta["reason"]
            else:
                stats.update(policy_version=self.policy_store.save(policy, meta), policy_gain=meta["holdout_gain"],
                             policy_kl=meta["kl"], policy_molecules=meta["molecules_used"], policy_entries=meta["entries"],
                             policy_ess=meta.get("ess"))
            stats["seconds_policy"] = round(time.time() - start, 1)
        if self.net_used:
            self._train_net(r, stats)

    def _start_values_at_reference(self, stats):
        """The untrained network says 0.5 everywhere, more than any finished molecule is worth, so the first searches would build
        huge molecules. Store a new untrained version whose value heads start at the mean outcome of the round-0 playouts."""
        if getattr(load_net(self.config)[0], "trained", True):
            return
        means = reference_outcome_means(self.config, self.buffer)
        if means is None:
            return
        version = self.net_store.save(initial_model(self.config, means), {
            "untrained": True, "heads": head_names(self.config), "outcome": "oracle", "run": self.config.run_name,
            "value_start": [round(float(m), 4) for m in means]})
        stats["net_value_start"] = [round(float(m), 4) for m in means]
        stats["net_version"] = version

    def _train_net(self, r, stats):
        """Fit the policy/value network on the samples the PUCT searches recorded (the newest `net.window`), warm-started from the
        previous version; stored as a new version of `paths.net_dir`."""
        start, net = time.time(), self.config.net
        if net.outcome == "oracle":
            if r == 0:                                       # the labelled playouts of round 0 are the reference of `gain vs prior` ...
                self._start_values_at_reference(stats)          # ... and the level the still untrained network's value heads start at
                return
            samples = load_samples(self.net_dir, net.window, net.window_rounds)
            stats.update({f"net_outcomes_{k}": v for k, v in attach_outcomes(self.config, samples, self.buffer).items()})
        elif r == 0 and net.pretrain and self.net_store.latest() is None:      # the bootstrap: no search has run yet
            samples = pretrain_samples(self.config, self.buffer, make_scorer(self.config.puct.scorer, ScorerContext(
                protein=self.config.protein, search_depth=self.config.search_depth)))
            stats["net_pretrain_samples"] = len(samples)
        else:
            samples = load_samples(self.net_dir, net.window)
        previous = load_net(self.config)[0]
        model, meta = train_net(self.config, samples, previous)
        if model is None:
            logger.info("No new network: %s", meta["reason"])
            stats["net_skipped"] = meta["reason"]
        else:
            stats.update(net_version=self.net_store.save(model, meta), net_samples=meta["samples"], net_policy_ce=meta["val_policy_ce"],
                         net_prior_ce=meta["val_prior_ce"], net_value_mse=meta["val_value_mse"],
                         net_value_baseline_mse=meta["val_value_baseline_mse"], net_epochs=meta["epochs"],
                         net_exposure=meta["exposure"], net_outcome_exposure=meta["outcome_exposure"])
        stats["seconds_net"] = round(time.time() - start, 1)


def _mean(values):
    return float(np.mean(values)) if values else None
