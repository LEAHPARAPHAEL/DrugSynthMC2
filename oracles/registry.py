"""Oracles by name (`oracle.use` in the configuration)."""

from oracles.base import Oracle
from settings.config import AUDIT_ORACLES, ORACLE_KINDS


def _binding(engine, genscore, cnn=False):
    def make(protein, config):
        from oracles.binding import BindingOracle

        return BindingOracle(protein, config, engine, genscore, cnn=cnn)
    return make


def _sa_score(protein, config):
    from oracles.sa import SaOracle

    return SaOracle()


def _qed(protein, config):
    from oracles.qed import QedOracle

    return QedOracle()


def _boltz2(protein, config):
    from oracles.boltz2 import Boltz2Oracle

    return Boltz2Oracle(protein, config)


_FACTORIES = {"unidock": _binding("unidock", False), "unidock_genscore": _binding("unidock", True),
              "gnina": _binding("gnina", False), "gnina_genscore": _binding("gnina", True),
              "unidock_cnn": _binding("unidock", False, True), "unidock_genscore_cnn": _binding("unidock", True, True),
              "sa_score": _sa_score,
              "qed": _qed, "boltz2": _boltz2}
assert set(_FACTORIES) == set(ORACLE_KINDS)
_AUDIT_FACTORIES = {"boltz2": _boltz2}          # the kinds the campaign's audit tier may use (also in `oracle.use` for boltz2)
assert set(_AUDIT_FACTORIES) == set(AUDIT_ORACLES)


def make_oracle(kind, protein, config) -> Oracle:
    factories = {**_FACTORIES, **_AUDIT_FACTORIES}
    if kind not in factories:
        raise ValueError(f"unknown oracle {kind!r}; known: {sorted(factories)}")
    return factories[kind](protein, config)


def make_oracles(protein, config):
    """The oracles of `config.oracle.use`, in that order."""
    return [make_oracle(kind, protein, config) for kind in config.oracle.use]
