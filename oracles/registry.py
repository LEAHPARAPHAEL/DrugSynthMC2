"""Oracles by name (`oracle.use` in the configuration)."""

from oracles.base import Oracle
from settings.config import ORACLE_KINDS


def _unidock_genscore(protein, config):
    from oracles.binding import UnidockGenscoreOracle

    return UnidockGenscoreOracle(protein, config)


def _sa_score(protein, config):
    from oracles.sa import SaOracle

    return SaOracle()


_FACTORIES = {"unidock_genscore": _unidock_genscore, "sa_score": _sa_score}
assert set(_FACTORIES) == set(ORACLE_KINDS)


def make_oracle(kind, protein, config) -> Oracle:
    if kind not in _FACTORIES:
        raise ValueError(f"unknown oracle {kind!r}; known: {sorted(_FACTORIES)}")
    return _FACTORIES[kind](protein, config)


def make_oracles(protein, config):
    """The oracles of `config.oracle.use`, in that order."""
    return [make_oracle(kind, protein, config) for kind in config.oracle.use]
