"""Does the persistent policy's fit suffer from selection bias? An offline test on the buffer of a finished `algorithm: sample` campaign.

    OMP_NUM_THREADS=1 python -m evaluation.policy_test.selection_bias --config configs/campaign_sample_tables5.yml

The labelled molecules are chosen by the surrogate (top 450 of the shortlist, 100 uncertain, 150 random from the pool), so imitating
them can pull the policy towards the surrogate's taste even though the labels are the oracle's. For every round k the script refits the
policy from the data up to round k in several ways (the same Newton fit, window and KL budget as `learning.policy_fit`) and judges each
fit on the RANDOM slice of round k+1: 150 molecules drawn without selection from the pool of the policy that really sampled them
(`logp` in the buffer meta = that policy's log-probability of the molecule's moves). Judged by
  - the Spearman correlation of  log pi'(m) - log pi(m)  (the fitted policy against the sampling one) with the molecule's oracle
    advantage (size-adjusted against the round-0 playouts): does the fit move probability towards what the oracle likes?
  - the self-normalised importance-sampling estimate of the oracle advantage under pi' (and its effective sample size),
  - the Spearman correlation of the same log-ratio with the surrogate's prediction: does the fit follow the surrogate's taste?
Variants: `current` (all labelled molecules of the window), `random` (only the random slices of the window), `random_all` (random slices
of every round + round 0, no window), `top` (only the top slices: the biased control), `resid` (advantage = oracle reward minus the
reward the surrogate PREDICTED, so only what the surrogate got wrong is learned).
"""

import argparse
import json
import logging
import os
import shutil

import numpy as np
from scipy.stats import spearmanr

from learning import policy_fit as pf
from learning.baseline import SizeBaseline
from learning.buffer import Buffer
from learning.rewards import product_rewards, training_values
from learning.trainer import is_holdout
from search.base import setup_process
from settings.config import Config

logger = logging.getLogger("selection_bias")


def fit_variant(config, replays, rows, reward, label):
    """(w per active table, scale, info) of the fit on `rows` with the raw `reward` (higher = better), as `fit_policy` does it."""
    s = config.policy
    records = [replays.get(r["smiles"], r["meta"]["sequence"]) for r in rows]
    keep = [i for i, rec in enumerate(records) if rec is not None and len(rec[2])]
    rows, reward, records = [rows[i] for i in keep], reward[keep], [records[i] for i in keep]
    smiles = [r["smiles"] for r in rows]
    heavy = pf._heavy_atoms(smiles)
    adv = pf.advantages(reward, heavy, s.size_window, s.max_advantage)
    held = np.array([is_holdout(x, s.holdout_fraction) for x in smiles])
    if adv is None or held.sum() < 5 or (~held).sum() < 5:
        return None, 0.0, {"reason": "no signal / too few"}
    active = [t for t, name in enumerate(pf.TABLES) if config.gnrpa.rates[name] > 0]
    hw = config.heuristic_weight

    def steps(mask):
        return pf.Steps([records[i] for i in np.where(mask)[0]], adv[mask], hw, active)

    tables = [len(replays.keys[t]) for t in active]
    _, best_it, zero, best = pf.fit_weights(steps(~held), steps(held), tables, s)
    if best_it == 0:
        return None, 0.0, {"reason": "no held-out gain", "n": len(rows)}
    everything = steps(np.ones(len(rows), bool))
    w = [np.zeros(n) for n in tables]
    for _ in range(best_it):
        pf._newton(everything, w, s.l2, s.max_weight, tables)
    scale = pf.scale_to_budget(everything, w, s.kl_budget)
    return (w, active), scale, {"n": len(rows), "iterations": best_it, "held_gain": best - zero, "scale": scale,
                                "kl": everything.kl(w, scale)}


def log_ratio(config, replays, rows, fitted, scale, epsilon):
    """log pi'(m) for every row (pi' = the fitted policy with the sampler's epsilon floor), plus log p0 of the prior (a check)."""
    records = [replays.get(r["smiles"], r["meta"]["sequence"]) for r in rows]
    hw = config.heuristic_weight
    w, active = fitted if fitted else ([], [])
    st = pf.Steps(records, np.ones(len(records)), hw, active or None) if active else pf.Steps(records, np.ones(len(records)), hw, [0])
    mol = np.repeat(np.arange(len(records)), [len(r[2]) for r in records])
    prior = st.log_softmax(st.beta)
    if fitted:
        shift = scale * sum(w[i][st.ids[:, i]] for i in range(len(w)))
        z = st.log_softmax(st.beta + shift)
        moved = np.add.reduceat(np.abs(shift), st.starts) > 0                    # the sampler mixes only where the policy has a say
        p = np.exp(z)
        mix = (1 - epsilon) * p + epsilon * np.exp(prior)
        p = np.where(moved[st.step_of], mix, p)
        logp = np.log(np.maximum(p, 1e-300))
    else:
        logp = prior
    out, out0 = np.zeros(len(records)), np.zeros(len(records))
    np.add.at(out, mol, logp[st.chosen])
    np.add.at(out0, mol, prior[st.chosen])
    return out, out0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="result/policy_test/selection_bias.json")
    parser.add_argument("--first", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = Config.from_yaml(args.config)
    setup_process(config)
    buffer = Buffer(config.run_path(config.paths.buffer_dir))
    scratch = "/tmp/claude-1000/s/330552616342/scratchpad/selbias"
    os.makedirs(scratch, exist_ok=True)
    cache = os.path.join(config.run_path(config.paths.policy_dir), pf.CACHE_FILE)
    shutil.copy(cache, os.path.join(scratch, pf.CACHE_FILE))
    replays = pf.Replays(scratch, pf.generator_digest(config))
    eps = config.sample.epsilon

    rows = [r for r in buffer.rows() if r["meta"].get("sequence")]
    label = pf._label(config)
    prod_rows, prod_values, _ = pf._target_rewards(config, rows, label)                 # the policy target (product) of every labelled row
    prod = dict(zip([r["smiles"] for r in prod_rows], prod_values))
    lab = {r["smiles"]: r["values"].get(label) for r in rows}
    pred = {r["smiles"]: r["meta"].get("pred_mean") for r in rows}
    # reward the surrogate predicted: the same product with the predicted label
    have_pred = [r for r in prod_rows if pred.get(r["smiles"]) is not None]
    pred_reward = dict(zip([r["smiles"] for r in have_pred],
                           product_rewards(config.policy_components(), config.product.floor, have_pred,
                                           [pred[r["smiles"]] for r in have_pred])))
    # fixed size baselines from the round-0 playouts (the prior's own molecules)
    ref = [r for r in prod_rows if r["source"].startswith("round0:")]
    ref_heavy = pf._heavy_atoms([r["smiles"] for r in ref])
    base_prod = SizeBaseline.fit(ref_heavy, np.array([prod[r["smiles"]] for r in ref]), window=config.policy.size_window,
                                 min_count=config.policy.baseline_min)
    base_lab = SizeBaseline.fit(ref_heavy, np.array([lab[r["smiles"]] for r in ref]), window=config.policy.size_window,
                                min_count=config.policy.baseline_min)
    newest = max(r["round"] for r in prod_rows)
    window = config.policy.window_rounds
    results = {}
    for k in range(args.first, newest):
        evals = [r for r in prod_rows if r["round"] == k + 1 and r["meta"].get("slice") == "random" and "logp" in r["meta"]]
        heavy = pf._heavy_atoms([r["smiles"] for r in evals])
        a_prod = np.array([prod[r["smiles"]] for r in evals]) - base_prod(heavy)
        a_lab = np.array([lab[r["smiles"]] for r in evals]) - base_lab(heavy)
        surrogate = np.array([pred[r["smiles"]] for r in evals], float)
        sampled = np.array([r["meta"]["logp"] for r in evals])
        pool = [r for r in prod_rows if r["round"] <= k]
        inside = [r for r in pool if r["round"] > k - window]
        variants = {
            "current": inside,
            "random": [r for r in inside if r["meta"].get("slice") == "random"],
            "random_all": [r for r in pool if r["meta"].get("slice") in ("random", "bootstrap")],
            "top": [r for r in inside if r["meta"].get("slice") == "top"],
            "resid": [r for r in inside if r["smiles"] in pred_reward],
        }
        for name, group in variants.items():
            reward = np.array([prod[r["smiles"]] for r in group])
            if name == "resid":
                reward = reward - np.array([pred_reward[r["smiles"]] for r in group])
            fitted, scale, info = fit_variant(config, replays, group, reward, label)
            entry = {"k": k, "eval_n": len(evals), **info}
            if fitted:
                new, prior_lp = log_ratio(config, replays, evals, fitted, scale, eps)
                ratio = new - sampled
                weights = np.exp(np.clip(ratio - ratio.max(), -50, 0))
                entry.update(
                    rho_prod=float(spearmanr(ratio, a_prod)[0]), rho_label=float(spearmanr(ratio, a_lab)[0]),
                    rho_surrogate=float(spearmanr(ratio, surrogate)[0]),
                    gain_prod=float((weights * a_prod).sum() / weights.sum() - a_prod.mean()),
                    gain_label=float((weights * a_lab).sum() / weights.sum() - a_lab.mean()),
                    ess=float(weights.sum() ** 2 / (weights ** 2).sum()), mean_log_ratio=float(ratio.mean()))
            results.setdefault(name, []).append(entry)
            logger.info("k=%d %-10s %s", k, name, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in entry.items()})
        # sanity: the prior alone must reproduce logp0 of the buffer
        _, prior_lp = log_ratio(config, replays, evals, None, 0.0, eps)
        logp0 = np.array([r["meta"]["logp0"] for r in evals])
        results.setdefault("_check", []).append({"k": k, "max_abs_prior_error": float(np.abs(prior_lp - logp0).max())})
    replays.save()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print()
    print(f"{'variant':<11}{'fits':>5}{'rho label':>11}{'rho prod':>10}{'rho surr':>10}{'gain label':>12}{'gain prod':>11}{'ESS':>7}{'KL':>7}")
    for name, entries in results.items():
        if name.startswith("_"):
            continue
        ok = [e for e in entries if "rho_prod" in e]
        if not ok:
            print(f"{name:<11}{0:>5}")
            continue
        m = lambda key: np.mean([e[key] for e in ok])
        print(f"{name:<11}{len(ok):>5}{m('rho_label'):>11.3f}{m('rho_prod'):>10.3f}{m('rho_surrogate'):>10.3f}{m('gain_label'):>12.4f}"
              f"{m('gain_prod'):>11.4f}{m('ess'):>7.1f}{m('kl'):>7.3f}")
    print("prior check, max |log p0 error|:", max(e["max_abs_prior_error"] for e in results["_check"]))


if __name__ == "__main__":
    main()
