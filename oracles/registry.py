"""Oracles by name (`oracle.use` in the configuration)."""

from oracles.base import Oracle
from settings.config import ORACLE_KINDS


def _binding(engine, genscore):
    def make(protein, config):
        from oracles.binding import BindingOracle

        return BindingOracle(protein, config, engine, genscore)
    return make


def _sa_score(protein, config):
    from oracles.sa import SaOracle

    return SaOracle()


_FACTORIES = {"unidock": _binding("unidock", False), "unidock_genscore": _binding("unidock", True),
              "gnina": _binding("gnina", False), "gnina_genscore": _binding("gnina", True), "sa_score": _sa_score}
assert set(_FACTORIES) == set(ORACLE_KINDS)


def make_oracle(kind, protein, config) -> Oracle:
    if kind not in _FACTORIES:
        raise ValueError(f"unknown oracle {kind!r}; known: {sorted(_FACTORIES)}")
    return _FACTORIES[kind](protein, config)


def make_oracles(protein, config):
    """The oracles of `config.oracle.use`, in that order."""
    return [make_oracle(kind, protein, config) for kind in config.oracle.use]
