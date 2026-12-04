"""Typed configuration for a single DSMC search run.

Precedence, lowest to highest: SearchConfig field defaults < a YAML file
passed via --config < explicit CLI flags. Both run_search.py and
compare_methods.py build one of these through SearchConfig.from_sources().

NMCS runs one scorer per level (--level N sets the depth, --level1 ..
--levelN <scorer> name the scorer of single levels); see
resolve_level_scorers() for how the unnamed levels are filled in.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Dict, List, Optional

from dsmc.constants import (
    DEFAULT_RUN,
    DEFAULT_SEARCH_DEPTH,
    DEFAULT_WORKERS,
    RESULT_MODES,
    RUN_ENV_VAR,
    SEARCH_ALGORITHMS,
    TIE_BREAKS,
)
from dsmc.scoring.registry import SCORER_NAMES

# The scorer of level 1 when --level1 is not given.
DEFAULT_LEVEL1_SCORER = "lipinski"
DEFAULT_NRPA_SCORER = "vina"

# Fields only meaningful for one algorithm; naming them for the other one is an error.
NMCS_ONLY_FIELDS = (
    "level_scorers", "width", "prune_ratio", "prune_playouts", "prune_window",
    "tie_break", "result", "best_secondary_scorer", "pool_estimates", "parallel_level",
)
NRPA_ONLY_FIELDS = ("scorer", "nrpa_batch")


def _env_int(name, default):
    return int(os.environ.get(name, default))


def resolve_level_scorers(level: int, overrides: Optional[Dict[int, str]] = None) -> List[str]:
    """Scorer name of every NMCS level, index 0 = level 1.

    Level 1 is `overrides[1]` or "lipinski"; any other level is `overrides[l]`
    or the scorer of the level below. Examples (level 3):
        {}                        -> lipinski, lipinski, lipinski
        {2: "aizynthfinder"}      -> lipinski, aizynthfinder, aizynthfinder
        {1: "vina", 3: "lipinski"} -> vina, vina, lipinski
    """
    overrides = overrides or {}
    for key, name in overrides.items():
        if not isinstance(key, int) or key < 1:
            raise ValueError(f"level scorer keys are levels 1..N, got {key!r}")
        if key > level:
            raise ValueError(f"--level{key} given but the search only has {level} level(s) (--level {level})")
        if name not in SCORER_NAMES:
            raise ValueError(f"unknown scorer {name!r} for level {key}; choose from {', '.join(SCORER_NAMES)}")
    names = []
    for lvl in range(1, level + 1):
        if lvl in overrides:
            names.append(overrides[lvl])
        elif lvl == 1:
            names.append(DEFAULT_LEVEL1_SCORER)
        else:
            names.append(names[-1])
    return names


def _normalise_level_scorers(raw) -> Dict[int, str]:
    """YAML gives `{1: vina}` (int keys) or `{"1": vina}`; accept both."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"level_scorers must be a mapping level -> scorer, got {raw!r}")
    out = {}
    for key, name in raw.items():
        try:
            out[int(key)] = name
        except (TypeError, ValueError):
            raise ValueError(f"level_scorers key {key!r} is not a level number") from None
    return out


@dataclasses.dataclass
class SearchConfig:
    protein: str = "ar"
    level: int = 4
    algorithm: str = "nmcs"                  # nmcs | nrpa
    search_depth: int = DEFAULT_SEARCH_DEPTH  # Vina(-GPU) search depth
    run: int = dataclasses.field(default_factory=lambda: _env_int(RUN_ENV_VAR, DEFAULT_RUN))
    heuristic_weight: float = 1.0            # weight of the n-gram heuristic in playouts
    timeout: float = 0.0                     # seconds per molecule, 0 = none
    persistent_cache: bool = False           # share scores between processes / runs (JSONL shards)
    workers: Optional[int] = None            # worker processes of the shared pool; None = CPU count, 1 = no pool

    # ---- NMCS only (None = not given; __post_init__ fills the NMCS defaults) ----
    level_scorers: Optional[Dict[int, str]] = None  # {level: scorer}, see resolve_level_scorers
    width: Optional[int] = None              # candidates sampled per node, 0 = every legal move
    prune_ratio: Optional[float] = None      # None = no pruning; else lazy-NMCS threshold ratio
    prune_playouts: Optional[int] = None     # estimate playouts per candidate (pruning only)
    prune_window: Optional[int] = None       # sliding-mean window, 0 = cumulative (pruning only)
    tie_break: Optional[str] = None          # none | lipinski
    result: Optional[str] = None             # best-terminal | frame-best
    best_secondary_scorer: Optional[str] = None  # best-terminal tie scorer (default: level-1 scorer)
    # Opt-in parallel variants (pool workers; RNG streams differ from the serial search):
    pool_estimates: Optional[bool] = None    # pruning estimate playouts of a node's candidates in the pool
    parallel_level: Optional[int] = None     # run the level-K sub-searches of a level K+1 node concurrently (0 = off)

    # ---- NRPA only ----
    scorer: Optional[str] = None             # default vina
    nrpa_batch: Optional[int] = None         # level-1 playouts per pool batch (1 = the original serial algorithm)

    def __post_init__(self):
        if self.algorithm not in SEARCH_ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm {self.algorithm!r}; expected one of {list(SEARCH_ALGORITHMS)}"
            )
        if self.level < 1:
            raise ValueError(f"--level must be >= 1, got {self.level}")
        if self.workers is not None and self.workers < 1:
            raise ValueError(f"--workers must be >= 1, got {self.workers}")
        self.level_scorers = _normalise_level_scorers(self.level_scorers)
        if self.algorithm == "nrpa":
            self._validate_nrpa()
        else:
            self._validate_nmcs()

    def _validate_nrpa(self):
        given = [f for f in NMCS_ONLY_FIELDS
                 if getattr(self, f) not in (None, {})]
        if given:
            raise ValueError(f"{', '.join(given)} only apply to --algorithm nmcs, not nrpa")
        if self.scorer is None:
            self.scorer = DEFAULT_NRPA_SCORER
        if self.nrpa_batch is None:
            self.nrpa_batch = 1
        if self.nrpa_batch < 1:
            raise ValueError("--nrpa-batch must be >= 1")
        if self.scorer not in SCORER_NAMES:
            raise ValueError(f"unknown scorer {self.scorer!r}; choose from {', '.join(SCORER_NAMES)}")
        self.level_scorers = None

    def _validate_nmcs(self):
        if self.scorer is not None:
            raise ValueError("--scorer only applies to --algorithm nrpa; use --level1..--levelN for nmcs")
        if self.nrpa_batch is not None:
            raise ValueError("--nrpa-batch only applies to --algorithm nrpa")
        resolve_level_scorers(self.level, self.level_scorers)  # validates keys and names
        if self.prune_ratio is None:
            stray = [f for f in ("prune_playouts", "prune_window") if getattr(self, f) is not None]
            if stray:
                raise ValueError(f"{', '.join(stray)} need --prune-ratio (pruning is off without it)")
        else:
            if self.prune_playouts is None:
                self.prune_playouts = 1
            if self.prune_window is None:
                self.prune_window = 0
            if self.prune_playouts < 0 or self.prune_window < 0:
                raise ValueError("--prune-playouts and --prune-window must be >= 0")
        if self.pool_estimates is None:
            self.pool_estimates = False
        if self.pool_estimates and not (self.prune_ratio is not None and self.prune_playouts >= 1):
            raise ValueError("--pool-estimates needs --prune-ratio and --prune-playouts >= 1")
        if self.parallel_level is None:
            self.parallel_level = 0
        if not 0 <= self.parallel_level < self.level:
            raise ValueError(f"--parallel-level must be 0 (off) or 1..{self.level - 1} (the search has {self.level} level(s))")
        if self.width is None:
            self.width = 0
        if self.width < 0:
            raise ValueError("--width must be >= 0")
        if self.tie_break is None:
            self.tie_break = "none"
        if self.result is None:
            self.result = "best-terminal"
        if self.tie_break not in TIE_BREAKS:
            raise ValueError(f"--tie-break must be one of {list(TIE_BREAKS)}, got {self.tie_break!r}")
        if self.result not in RESULT_MODES:
            raise ValueError(f"--result must be one of {list(RESULT_MODES)}, got {self.result!r}")
        if self.best_secondary_scorer is not None:
            if self.best_secondary_scorer not in SCORER_NAMES:
                raise ValueError(f"unknown scorer {self.best_secondary_scorer!r} for --best-secondary-scorer")
            if self.result != "best-terminal":
                raise ValueError("--best-secondary-scorer only applies with --result best-terminal")
        self.level_scorers = {k: v for k, v in sorted(self.level_scorers.items())}

    # ------------------------------------------------------------------ helpers
    @property
    def pruning(self) -> bool:
        return self.prune_ratio is not None

    def resolved_level_scorers(self) -> List[str]:
        """NMCS: scorer name per level (index 0 = level 1)."""
        return resolve_level_scorers(self.level, self.level_scorers)

    def secondary_scorer_name(self) -> str:
        return self.best_secondary_scorer or self.resolved_level_scorers()[0]

    def describe(self) -> str:
        """Multi-line summary logged at start (includes the per-level table)."""
        lines = [
            f"Protein:    {self.protein}",
            f"Algorithm:  {self.algorithm}",
            f"Level:      {self.level}",
            f"Run:        {self.run}",
            f"Heuristic weight: {self.heuristic_weight}   Timeout: {self.timeout}",
        ]
        if self.algorithm == "nrpa":
            lines.append(f"Scorer:     {self.scorer} (tie-break: lipinski)   Batch: {self.nrpa_batch}")
        else:
            names = self.resolved_level_scorers()
            for lvl in range(self.level, 0, -1):
                src = "set" if lvl in self.level_scorers else "inherited" if lvl > 1 else "default"
                lines.append(f"  level {lvl}: {names[lvl - 1]} ({src})")
            lines.append(
                f"Width: {self.width or 'all legal moves'}   Tie-break: {self.tie_break}   "
                f"Result: {self.result}"
                + (f" (ties on {self.secondary_scorer_name()})" if self.result == "best-terminal" else "")
            )
            if self.pruning:
                lines.append(
                    f"Pruning: ratio {self.prune_ratio}, {self.prune_playouts} estimate playout(s), "
                    f"window {self.prune_window or 'cumulative'}"
                )
            else:
                lines.append("Pruning: off")
            if self.pool_estimates or self.parallel_level:
                lines.append(f"Pool variants: estimates {'on' if self.pool_estimates else 'off'}, "
                             f"parallel level {self.parallel_level or 'off'}")
        lines.append(f"Persistent score cache: {'on' if self.persistent_cache else 'off'}   "
                     f"Workers: {self.workers if self.workers is not None else f'{DEFAULT_WORKERS} (default)'}")
        return "\n".join(lines)

    def fingerprint(self) -> dict:
        """What must be identical for a checkpoint to be resumable (not the
        timeout, run number or anything that only changes logging)."""
        data = {
            "algorithm": self.algorithm,
            "protein": self.protein,
            "level": self.level,
            "search_depth": self.search_depth,
            "heuristic_weight": self.heuristic_weight,
        }
        if self.algorithm == "nrpa":
            data["scorer"] = self.scorer
            data["nrpa_batch"] = self.nrpa_batch
        else:
            data.update(
                level_scorers=self.resolved_level_scorers(),
                width=self.width,
                prune_ratio=self.prune_ratio,
                prune_playouts=self.prune_playouts,
                prune_window=self.prune_window,
                tie_break=self.tie_break,
                result=self.result,
                pool_estimates=self.pool_estimates,
                parallel_level=self.parallel_level,
                secondary=self.secondary_scorer_name() if self.result == "best-terminal" else None,
            )
        return data

    @classmethod
    def from_sources(cls, yaml_path=None, cli_overrides=None) -> "SearchConfig":
        """Merge dataclass defaults, then a YAML file's contents, then non-None CLI
        overrides. `level_scorers` merges level by level (a CLI --level2 replaces
        only level 2 of the YAML mapping)."""
        data = {}
        if yaml_path:
            import yaml  # only needed when --config is actually used

            with open(yaml_path) as f:
                loaded = yaml.safe_load(f) or {}
            valid_fields = {field.name for field in dataclasses.fields(cls)}
            unknown = set(loaded) - valid_fields
            if unknown:
                raise ValueError(f"Unknown key(s) in {yaml_path}: {sorted(unknown)}")
            data.update(loaded)
        level_scorers = _normalise_level_scorers(data.get("level_scorers"))
        for key, value in (cli_overrides or {}).items():
            if key == "level_scorers":
                level_scorers.update(_normalise_level_scorers(value))
            elif value is not None:
                data[key] = value
        if level_scorers:
            data["level_scorers"] = level_scorers
        return cls(**data)
