import logging
import math
import random

logger = logging.getLogger(__name__)


def softmaxChoice(l, rng=random):
    r = rng.random()
    total = sum(math.exp(x) for x in l)

    cumulative_prob = 0
    for i, value in enumerate(l):
        cumulative_prob += math.exp(value) / total

        if cumulative_prob >= r:
            return i

    # if no i was returned, move is the last
    logger.warning(f"softmaxChoice fell through to fallback index: {r=} {total=} {cumulative_prob=} values={l}")
    return len(l) - 1
