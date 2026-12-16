"""Per-round report: `rounds.jsonl` (one JSON row per finished round) and `report.md` (the table the owner reads)."""

import json
import os


def _fmt(value, digits=3):
    return "-" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def upsert_row(state_dir, row):
    """Write the row of a round, replacing an earlier row of the same round (a resumed round finishes twice)."""
    rows = [r for r in read_rows(state_dir) if r["round"] != row["round"]] + [row]
    with open(os.path.join(state_dir, "rounds.jsonl"), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["round"])))


def read_rows(state_dir):
    path = os.path.join(state_dir, "rounds.jsonl")
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


COLUMNS = [("round", "round", 0), ("kind", "kind", 0), ("model", "model_used", 0), ("candidates", "candidates", 0),
           ("width", "width", 0), ("timeout", "search_timeout", 0),
           ("playouts", "playouts", 0), ("pool reward", "pool_reward_mean", 3), ("shortlist reward", "shortlist_reward_mean", 3),
           ("sampling entropy", "sample_entropy", 2),
           ("labelled", "labelled", 0), ("label failures", "label_failures", 0),
           ("prospective rho (all)", "rho_all", 2), ("prospective rho (random)", "rho_random", 2),
           ("oracle mean: top", "oracle_top", 2), ("oracle mean: random", "oracle_random", 2), ("oracle best", "oracle_best", 2),
           ("oracle mean: all", "oracle_all", 2), ("oracle mean: results", "oracle_results", 2),
           ("gain vs prior (all)", "gain_all", 2), ("gain vs prior (top)", "gain_top", 2), ("gain vs prior (results)", "gain_result", 2),
           ("distinct results", "div_distinct", 2), ("diversity", "div_internal", 3), ("diversity (top 20%)", "div_top_internal", 3),
           ("scaffolds / molecule", "div_scaffolds", 2), ("scaffolds / molecule (top 20%)", "div_top_scaffolds", 2),
           ("top scaffold share (top 20%)", "div_top_scaffold_share", 3), ("novelty vs earlier rounds", "div_novelty", 3),
           ("audited", "audit_total", 0), ("audit rho", "audit_rho", 2), ("audit: top", "audit_top", 3), ("audit: random", "audit_random", 3),
           ("trained", "version_trained", 0), ("holdout rho", "holdout_rho", 2),
           ("policy used", "policy_used", 0), ("policy fitted", "policy_version", 0), ("policy holdout gain", "policy_gain", 3),
           ("policy KL", "policy_kl", 3), ("policy ESS", "policy_ess", 0),
           ("net used", "net_used", 0), ("net fitted", "net_version", 0), ("net samples", "net_samples_recorded", 0),
           ("net policy CE", "net_policy_ce", 3), ("net prior CE", "net_prior_ce", 3), ("net value MSE", "net_value_mse", 4),
           ("net value MSE (mean only)", "net_value_baseline_mse", 4),
           ("net outcomes labelled", "net_outcomes_labelled", 0), ("net exposure / sample", "net_exposure", 2), ("net exposure / outcome", "net_outcome_exposure", 1), ("buffer", "buffer_size", 0),
           ("s generate", "seconds_generate", 0), ("s label", "seconds_label", 0), ("s audit", "seconds_audit", 0), ("s train", "seconds_train", 0),
           ("s net", "seconds_net", 0)]


def write_report(state_dir, rows, target, maximize):
    lines = [f"# Campaign report\n",
             f"Target column `{target}` ({'higher' if maximize else 'lower'} = better). Prospective rho = Spearman between the model "
             "that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). "
             "`gain vs prior` = the oracle target of the molecules of the round minus that of the prior's own playouts (round 0) "
             "of the same size: the number that must rise for the loop to work. A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that "
             "falls below `random` means the searches are exploiting the model. With an audit tier: `audited` = molecules with the audit label so far, "
             "`audit rho` = Spearman between the target and the audit label over them (the best are chosen by the target, so it is "
             "low by construction unless `audit.random` adds an unbiased sample), `audit: top` / `random` = this round's mean audit label.\n",
             "| " + " | ".join(name for name, _, _ in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key), digits) for _, key, digits in COLUMNS) + " |")
    with open(os.path.join(state_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
