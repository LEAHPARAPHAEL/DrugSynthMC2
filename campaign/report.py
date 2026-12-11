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
           ("labelled", "labelled", 0), ("label failures", "label_failures", 0),
           ("prospective rho (all)", "rho_all", 2), ("prospective rho (random)", "rho_random", 2),
           ("oracle mean: top", "oracle_top", 2), ("oracle mean: random", "oracle_random", 2), ("oracle best", "oracle_best", 2),
           ("oracle mean: all", "oracle_all", 2), ("oracle mean: results", "oracle_results", 2),
           ("trained", "version_trained", 0), ("holdout rho", "holdout_rho", 2), ("buffer", "buffer_size", 0),
           ("s generate", "seconds_generate", 0), ("s label", "seconds_label", 0), ("s train", "seconds_train", 0)]


def write_report(state_dir, rows, target, maximize):
    lines = [f"# Campaign report\n",
             f"Target column `{target}` ({'higher' if maximize else 'lower'} = better). Prospective rho = Spearman between the model "
             "that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). "
             "A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that "
             "falls below `random` means the searches are exploiting the model.\n",
             "| " + " | ".join(name for name, _, _ in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(key), digits) for _, key, digits in COLUMNS) + " |")
    with open(os.path.join(state_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
