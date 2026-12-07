"""Product of several scorers, each mapped to a factor in [0, 1] (higher = better)."""

import logging
import math

from scoring.base import Scorer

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
    the product is cheap / parallel-safe only if every component is.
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
        self.cheap = all(c[0].cheap for c in self.components)
        self.parallel_safe = all(c[0].parallel_safe for c in self.components)

    def cache_key_params(self):
        return (self.floor, tuple((s.name, s.cache_key_params(), worst, best, weight)
                                  for s, worst, best, weight in self.components))

    def score(self, state) -> float:
        total = 1.0
        for scorer, worst, best, weight in self.components:
            raw = scorer.score(state)
            if not isinstance(raw, (int, float)) or scorer.is_failure(raw):
                return FAILED_PRODUCT_SCORE
            factor = max(self.floor, unit_factor(raw, worst, best))
            total *= factor ** weight
        return total

    def __repr__(self):
        return "ProductScorer(" + " x ".join(f"{s.name}[{w:g}->0,{b:g}->1]^{wt:g}" for s, w, b, wt in self.components) + ")"
