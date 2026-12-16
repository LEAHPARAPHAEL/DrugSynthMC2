"""Product of several scorers, each mapped to a factor in [0, 1] (higher = better)."""

import logging
import math

from scoring.base import BATCH, CHEAP, WORKER, Scorer

logger = logging.getLogger(__name__)

FAILED_PRODUCT_SCORE = -1.0      # below every real value (those are in [0, 1])


def unit_factor(raw, worst, best):
    """Linear map of `raw` from [worst, best] to [0, 1], clipped (worst may be above best: lower = better)."""
    return min(1.0, max(0.0, (raw - worst) / (best - worst)))


class ProductScorer(Scorer):
    """prod_i factor_i ** weight_i, where factor_i is the raw score of component i mapped to [0, 1] by its
    `worst` / `best` values (a scorer's `unit_range` when the component does not give them) and raised to its
    weight. In [0, 1], higher is better. One component failing (e.g. docking, a route search) makes the
    whole score a failure: `FAILED_PRODUCT_SCORE`, never selected. With `floor` > 0 no factor falls below it.

    Components are scored one after the other and are not cached individually (the cache holds the product);
    the product runs where its most demanding component runs: BATCH if any component is (it then needs the
    parent process), else WORKER if any is, else CHEAP.
    """

    name = "product"
    maximize = True
    failure_value = FAILED_PRODUCT_SCORE
    unit_range = (0.0, 1.0)

    def __init__(self, components, floor=0.0):
        """`components`: list of (scorer, worst, best, weight) with a Scorer and the raw values of factor 0 / 1."""
        if not components:
            raise ValueError("a product scorer needs at least one component")
        self.components = [(scorer, float(worst), float(best), float(weight)) for scorer, worst, best, weight in components]
        self.floor = float(floor)
        kinds = {c[0].kind for c in self.components}
        self.kind = BATCH if BATCH in kinds else WORKER if WORKER in kinds else CHEAP

    def cache_key_params(self):
        return (self.floor, tuple((s.name, s.cache_key_params(), worst, best, weight)
                                  for s, worst, best, weight in self.components))

    def score(self, state) -> float:
        return self.score_many([state])[0]

    def factors_many(self, states):
        """(n, components) array: the factor of every component (`worst`/`best` map, at least `floor`, before the weight);
        NaN where the component failed. Each component scores the whole batch, so a batch component is called once."""
        import numpy as np

        factors = np.full((len(states), len(self.components)), np.nan)
        for c, (scorer, worst, best, _) in enumerate(self.components):
            for i, raw in enumerate(scorer.score_many(states)):
                if isinstance(raw, (int, float)) and not scorer.is_failure(raw):
                    factors[i, c] = max(self.floor, unit_factor(raw, worst, best))
        return factors

    def combine(self, factors) -> float:
        """The product score of one row of `factors_many` (FAILED_PRODUCT_SCORE when a component failed)."""
        total = 1.0
        for value, (_, _, _, weight) in zip(factors, self.components):
            if value != value:                                  # NaN: that component failed
                return FAILED_PRODUCT_SCORE
            total *= float(value) ** weight
        return total

    def score_many(self, states) -> list:
        """A state with a failed component gets FAILED_PRODUCT_SCORE."""
        return [self.combine(row) for row in self.factors_many(states)]

    def __repr__(self):
        return "ProductScorer(" + " x ".join(f"{s.name}[{w:g}->0,{b:g}->1]^{wt:g}" for s, w, b, wt in self.components) + ")"
