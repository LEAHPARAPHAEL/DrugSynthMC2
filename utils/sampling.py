import logging
import math
import random

logger = logging.getLogger(__name__)


def softmax_choice(l, rng=random):
    r = rng.random()
    # Shifting by the max leaves the distribution unchanged but keeps exp()
    # from underflowing every weight to 0 (-> ZeroDivisionError) when all
    # log-weights are very negative.
    shift = max(l)
    total = sum(math.exp(x - shift) for x in l)

    cumulative_prob = 0
    for i, value in enumerate(l):
        cumulative_prob += math.exp(value - shift) / total

        if cumulative_prob >= r:
            return i

    # if no i was returned, move is the last
    logger.warning(f"softmax_choice fell through to fallback index: {r=} {total=} {cumulative_prob=} values={l}")
    return len(l) - 1
