"""What the fits learn from: the target column of the buffer, with the audit tier's labels in place of it.

A molecule the audit oracle (Boltz-2) relabelled trains with the audit value mapped onto the scale of the target
(`AuditConfig.map_to_target`) and weighs `audit.weight`; every other molecule trains with its target value and weight 1.
The buffer keeps both labels, so nothing is lost when the mapping or the weight changes. Used by the surrogate trainer
(`learning/trainer.py`) and the persistent policy fit (`learning/policy_fit.py`).
"""

import numpy as np

from scoring.product import unit_factor


def training_values(rows, target, audit):
    """(rows, values, weights) of the buffer rows that have `target`: the value to learn and the weight of each."""
    rows = [r for r in rows if target in r["values"]]
    values = np.array([r["values"][target] for r in rows], dtype=np.float64)
    weights = np.ones(len(rows))
    if audit.used:
        for i, row in enumerate(rows):
            if audit.column in row["values"]:
                values[i] = audit.map_to_target(row["values"][audit.column])
                weights[i] = audit.weight
    return rows, values, weights


def product_rewards(components, floor, rows, values):
    """The search's product reward (`Config.policy_components()`) of labelled molecules: the label component takes `values`
    (the target column, with audit labels in place), the others their stored columns; NaN for a molecule that lacks one."""
    rewards = np.full(len(rows), np.nan)
    for i, row in enumerate(rows):
        reward = 1.0
        for column, worst, best, weight, is_label in components:
            raw = values[i] if is_label else row["values"].get(column)
            if raw is None:
                reward = np.nan
                break
            reward *= max(floor, unit_factor(raw, worst, best)) ** weight
        rewards[i] = reward
    return rewards


def outcome_vectors(components, floor, rows):
    """`net.outcome: oracle`: the (n, 1 + k) array [product, factor_1 .. factor_k] of labelled rows, `components` = `Config.outcome_components()`
    ([(column, worst, best, weight)]); the factor is the stored column mapped by (worst, best), clipped, at least `floor`, the product
    takes the weights. A row that lacks a column (not labelled, an oracle failure) is NaN throughout."""
    out = np.full((len(rows), 1 + len(components)), np.nan)
    for i, row in enumerate(rows):
        if row is None:
            continue
        raw = [row["values"].get(column) for column, _, _, _ in components]
        if any(v is None for v in raw):
            continue
        factors = [max(floor, unit_factor(v, worst, best)) for v, (_, worst, best, _) in zip(raw, components)]
        out[i, 1:] = factors
        out[i, 0] = np.prod([f ** weight for f, (_, _, _, weight) in zip(factors, components)])
    return out


def consensus_value(values, components, combine="min"):
    """The derived label of `oracle.consensus`: each component column of `values` mapped to [0, 1] (`worst` -> 0, `best` -> 1,
    clipped) and combined by `min` (all must agree) or `mean`; None when a column is missing."""
    factors = []
    for entry in components:
        raw = values.get(entry["column"])
        if raw is None:
            return None
        factors.append(unit_factor(raw, entry["worst"], entry["best"]))
    if not factors:
        return None
    return min(factors) if combine == "min" else sum(factors) / len(factors)
