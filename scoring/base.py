"""The Scorer interface every search objective implements."""

import math

# Sentinel scores (lower = better for docking and synthesis, so a failure must be high).
FAILED_DOCKING_SCORE = 1000.0
FAILED_SYNTHESIS_SCORE = 1000.0
UNSOLVED_SYNTHESIS_SCORE = 1.0


class Scorer:
    """Turns a `State` into one raw number.

    Subclasses set the class attributes below and implement `score()`.
    Instances must be picklable (they are sent to pool workers), so keep only
    plain data on them and import heavy modules inside `score()`.

    Attributes:
        name: registry name ("lipinski", "vina", "aizynthfinder").
        maximize: True if a higher raw value is better (Lipinskiness);
            False if lower is better (docking affinity, synthesis score).
        cheap: True if scoring costs microseconds (never worth a pool
            round-trip or a cache entry).
        parallel_safe: True if several processes may call `score()` at the
            same time without clobbering each other.
        failure_value: raw value returned when scoring failed; None if the
            scorer cannot fail. For a minimised scorer it is a high value
            (1000.0), for a maximised one a value below every real score.
        unit_range: (worst, best) raw values that map to 0 and 1 when the score
            is used as a factor of a `product` scorer; None when the scorer has
            no natural range (the product config must then give one).
    """

    name = ""
    maximize = False
    cheap = False
    parallel_safe = False
    failure_value = None
    unit_range = None

    def score(self, state) -> float:
        """Raw score of a (terminal or partial) state. Never raises: a failed
        evaluation returns `failure_value`."""
        raise NotImplementedError

    def utility(self, raw: float) -> float:
        """Direction-normalised value: higher is always better (exact negation
        for minimised scorers, so no precision is lost)."""
        return raw if self.maximize else -raw

    def is_failure(self, raw: float) -> bool:
        """True if `raw` is a failure sentinel (or not a finite number) and the
        candidate must never be selected as best."""
        if self.failure_value is None:
            return False
        if not math.isfinite(raw):
            return True
        return raw <= self.failure_value if self.maximize else raw >= self.failure_value

    def cache_key_params(self) -> tuple:
        """Everything besides the SMILES that changes the score (protein,
        search depth, solver limits ...): part of every cache key."""
        return ()

    def __repr__(self):
        return f"{type(self).__name__}{self.cache_key_params()}"
