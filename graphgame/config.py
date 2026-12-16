"""Parameters of the graph generator (to become a section of `settings.config.Config` when it is plugged in)."""

import dataclasses
from dataclasses import dataclass
from typing import Optional, Union

SHAPE_BIN_DEFAULTS = {"size": [10, 16, 22, 28], "rings": [1, 2, 3], "aromatic": [1, 2], "frontier": [1, 4]}
SHAPE_FEATURES = tuple(SHAPE_BIN_DEFAULTS)

Cap = Union[int, str, None]     # "data" = the permissive default of the model, an int = override, None = no cap


@dataclass
class GraphGameConfig:
    # Molecular weight of the molecule with every free valence filled by hydrogen (what STOP produces).
    # STOP is illegal below the minimum (and so is any move after which the molecule could no longer grow
    # to it); a move that would make the lightest possible finished molecule exceed the maximum is illegal.
    min_mol_weight: float = 150.0
    max_mol_weight: float = 800.0
    # Ring caps. "data" = the largest value reached by >= min_count molecules of the reference set,
    # an integer overrides it, null removes the cap.
    max_rings: Cap = "data"                  # rings in the whole molecule
    max_ring_system: Cap = "data"            # rings in one group of rings that share atoms
    min_ring_size: Cap = "data"              # atoms of the smallest cycle through a new ring bond
    max_ring_size: Cap = "data"
    # A ring that runs across an aromatic ring (along two of its bonds, through an atom that is in no other
    # ring) is a macrocycle in the data: the smallest ones have 11 atoms (7 molecules show a 5-atom one, an
    # artefact of aromaticity perception). Smaller rings of that kind are refused.
    aromatic_bridge_min_ring: int = 11
    # The first atom of a molecule. "any": the first move of a molecule chooses it among the atom types the data allows
    # (C N O S F Cl and the charged N / O of nitro and N-oxide groups; the playout prior weights them by how many reference
    # molecules contain such a non-aromatic atom). "carbon": every molecule starts from an aliphatic carbon (the first
    # version of the generator; the start state is then already one atom).
    first_atom: str = "any"
    # Where the data comes from (the run's `graph` section): the reference molecules the patterns are counted in,
    # the minimum number of molecules a pattern needs, a folder for the fitted model / prior (a few KB, reused
    # by every process and every run with the same reference and rules), and whether to use the prior
    # (`heuristic_weight` of the run then scales it; false = uniform playouts).
    reference: str = "data/drugs/standardized.csv"
    min_count: int = 3
    cache_dir: str = "data/graph"
    use_prior: bool = True
    # Prior only (the search is free to ignore it): the STOP preference rises from this fraction of
    # max_mol_weight up, by `stop_ramp_strength` log-odds at the maximum (graphgame.prior).
    stop_ramp_start: float = 0.8
    stop_ramp_strength: float = 5.0          # log-odds added to the STOP preference at max_mol_weight (0 = no ramp)
    # The "shape" table of the adaptive GNRPA policy (graphgame.prior.shape_key): its key is the KIND of move (atom element, close ring
    # size, unit, fuse, advance, stop) crossed with a few coarse features of the whole molecule built so far, so that the policy can
    # learn global preferences ("close rings later", "stop earlier when large") with about 200 keys instead of one per focus context.
    # Features: size (heavy atoms), rings, aromatic (aromatic rings), frontier (atoms not yet grown). shape_bins: the upper edges of
    # each feature's buckets (n edges = n + 1 buckets: the value is bucketed by the number of edges <= value).
    # Speed only (not part of any fingerprint): how many states keep their legal moves, signatures, priors and policy codes in memory
    # (least recently used first out; about 40 KB each; 0 = off). The early states of a molecule recur in many playouts.
    state_cache: int = 1000
    shape_features: list = dataclasses.field(default_factory=lambda: ["size", "rings"])
    shape_bins: dict = dataclasses.field(default_factory=lambda: {k: list(v) for k, v in SHAPE_BIN_DEFAULTS.items()})

    def __post_init__(self):
        if self.max_mol_weight < self.min_mol_weight + 30:
            raise ValueError("graph.max_mol_weight must be at least 30 above graph.min_mol_weight")
        for name in ("max_rings", "max_ring_system", "min_ring_size", "max_ring_size"):
            value = getattr(self, name)
            if not (value is None or value == "data" or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)):
                raise ValueError(f"graph.{name} must be 'data', null or an integer >= 1, got {value!r}")
        if not isinstance(self.state_cache, int) or isinstance(self.state_cache, bool) or self.state_cache < 0:
            raise ValueError(f"graph.state_cache must be an integer >= 0, got {self.state_cache!r}")
        if self.min_count < 1:
            raise ValueError("graph.min_count must be >= 1")
        if self.first_atom not in ("any", "carbon"):
            raise ValueError(f"graph.first_atom must be 'any' or 'carbon', got {self.first_atom!r}")
        if not self.reference or not self.cache_dir:
            raise ValueError("graph.reference and graph.cache_dir must be set")
        if self.aromatic_bridge_min_ring < 3:
            raise ValueError("graph.aromatic_bridge_min_ring must be >= 3")
        if self.stop_ramp_strength < 0:
            raise ValueError("graph.stop_ramp_strength must be >= 0")
        if not 0.0 < self.stop_ramp_start <= 1.0:
            raise ValueError("graph.stop_ramp_start must be in (0, 1]")
        if not isinstance(self.shape_features, list) or set(self.shape_features) - set(SHAPE_FEATURES):
            raise ValueError(f"graph.shape_features must be a list with items from {list(SHAPE_FEATURES)}, got {self.shape_features!r}")
        if not isinstance(self.shape_bins, dict) or set(self.shape_bins) - set(SHAPE_FEATURES):
            raise ValueError(f"graph.shape_bins must be a mapping with keys from {list(SHAPE_FEATURES)}, got {self.shape_bins!r}")
        self.shape_bins = {name: list(self.shape_bins.get(name, SHAPE_BIN_DEFAULTS[name])) for name in SHAPE_FEATURES}
        for name, edges in self.shape_bins.items():
            if edges != sorted(set(edges)) or not all(isinstance(e, int) and not isinstance(e, bool) for e in edges):
                raise ValueError(f"graph.shape_bins.{name} must be strictly increasing integers, got {edges!r}")

    def resolved_caps(self, model) -> dict:
        """The four caps as integers (no cap = a huge number)."""
        out = {}
        for name in ("max_rings", "max_ring_system", "min_ring_size", "max_ring_size"):
            value = getattr(self, name)
            out[name] = model.default_caps[name] if value == "data" else (10 ** 6 if value is None and name != "min_ring_size" else (3 if value is None else value))
        return out

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "GraphGameConfig":
        data = dict(data or {})
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown graph key(s): {sorted(unknown)}")
        return cls(**data)
