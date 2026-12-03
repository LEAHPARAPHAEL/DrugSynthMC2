"""Typed configuration for a single DSMC search run.

Precedence, lowest to highest: SearchConfig field defaults < a YAML file
passed via --config < explicit CLI flags. Both run_search.py and
compare_methods.py build one of these through load_search_config() instead
of each re-implementing the same env-var reads and argparse defaults.
"""

from __future__ import annotations

import dataclasses
import os

from dsmc.constants import (
    DEFAULT_RUN,
    DEFAULT_SEARCH_DEPTH,
    RUN_ENV_VAR,
    SEARCH_DEPTH_ENV_VAR,
    SEARCH_METHODS,
)


def _env_int(name, default):
    return int(os.environ.get(name, default))


@dataclasses.dataclass
class SearchConfig:
    protein: str = "ar"
    level: int = 4
    method: str = "revnmcs"       # revnmcs | lazy_nmcs_v3 | nrpa
    search_depth: int = dataclasses.field(
        default_factory=lambda: _env_int(SEARCH_DEPTH_ENV_VAR, DEFAULT_SEARCH_DEPTH)
    )
    run: int = dataclasses.field(default_factory=lambda: _env_int(RUN_ENV_VAR, DEFAULT_RUN))
    heuristic_w: float = 1.0
    timeout: float = 0.0
    # lazy_nmcs_v3-specific; ignored by the other methods.
    r: float = 0.5
    p: int = 1
    p_budget: int = 0
    sliding: int = 0

    def __post_init__(self):
        # The CLI restricts --method with argparse choices, but a YAML file
        # bypasses that, and run_search used to fall through to NRPA.
        if self.method not in SEARCH_METHODS:
            raise ValueError(
                f"Unknown method {self.method!r}; expected one of {list(SEARCH_METHODS)}"
            )

    @classmethod
    def from_sources(cls, yaml_path=None, cli_overrides=None) -> "SearchConfig":
        """Merge dataclass defaults, then a YAML file's contents, then non-None CLI overrides."""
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
        if cli_overrides:
            data.update({k: v for k, v in cli_overrides.items() if v is not None})
        return cls(**data)
