"""Build scorers by name. `register_scorer` lets tests (or a new objective)
plug in a scorer without touching the search code."""

from dataclasses import dataclass
from typing import Callable, Dict, Optional

from scoring.base import Scorer

# The scorers a config file can name.
SCORER_NAMES = ("lipinski", "vina", "aizynthfinder", "askcos")


@dataclass(frozen=True)
class ScorerContext:
    """Everything a scorer factory may need from the run configuration."""

    protein: Optional[str] = None
    search_depth: Optional[int] = None   # None = `search_depth` of the active config
    o_to_c_target: Optional[float] = None
    n_to_c_target: Optional[float] = None


def _make_lipinski(ctx: ScorerContext) -> Scorer:
    from scoring.lipinski import LipinskiScorer

    return LipinskiScorer(ctx.o_to_c_target, ctx.n_to_c_target)


def _make_vina(ctx: ScorerContext) -> Scorer:
    from scoring.vina import VinaScorer

    if not ctx.protein:
        raise ValueError("the 'vina' scorer needs a protein")
    if ctx.search_depth is None:
        from settings.config import active

        return VinaScorer(ctx.protein, active().search_depth)
    return VinaScorer(ctx.protein, ctx.search_depth)


def _make_aizynthfinder(ctx: ScorerContext) -> Scorer:
    from scoring.aizynth import AiZynthScorer

    return AiZynthScorer()


def _make_askcos(ctx: ScorerContext) -> Scorer:
    from scoring.askcos import AskcosScorer

    return AskcosScorer()


_FACTORIES: Dict[str, Callable[[ScorerContext], Scorer]] = {
    "lipinski": _make_lipinski,
    "vina": _make_vina,
    "aizynthfinder": _make_aizynthfinder,
    "askcos": _make_askcos,
}


def register_scorer(name: str, factory: Callable[[ScorerContext], Scorer]) -> None:
    """Add (or replace) the factory used by `make_scorer(name, ...)`."""
    _FACTORIES[name] = factory


def unregister_scorer(name: str) -> None:
    _FACTORIES.pop(name, None)


def scorer_names() -> tuple:
    """Names currently registered (the built-ins plus anything registered)."""
    return tuple(_FACTORIES)


def make_scorer(name: str, ctx: Optional[ScorerContext] = None) -> Scorer:
    if name not in _FACTORIES:
        raise ValueError(f"unknown scorer {name!r}; choose from {', '.join(_FACTORIES)}")
    return _FACTORIES[name](ctx or ScorerContext())
