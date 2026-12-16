"""Build scorers by name. `register_scorer` lets tests (or a new objective)
plug in a scorer without touching the search code."""

from dataclasses import dataclass
from typing import Callable, Dict, Optional

from scoring.base import Scorer

# The scorers a config file can name.
SCORER_NAMES = ("lipinski", "vina", "aizynthfinder", "askcos", "surrogate", "sa_score", "qed", "net_label", "product")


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


def _make_surrogate(ctx: ScorerContext) -> Scorer:
    from scoring.surrogate import SurrogateScorer

    return SurrogateScorer(ctx.protein)


def _make_sa_score(ctx: ScorerContext) -> Scorer:
    from scoring.sa import SAScorer

    return SAScorer()


def _make_qed(ctx: ScorerContext) -> Scorer:
    from scoring.qed import QedScorer

    return QedScorer()


def _make_net_label(ctx: ScorerContext) -> Scorer:
    from scoring.netlabel import NetLabelScorer

    return NetLabelScorer()


def _make_product(ctx: ScorerContext) -> Scorer:
    """The product of the `product.components` of the active configuration (each built with the same context)."""
    from scoring.product import ProductScorer
    from settings.config import active

    settings = active().product
    if not settings.components:
        raise ValueError("the 'product' scorer needs product.components in the configuration")
    parts = []
    for entry in settings.components:
        scorer = make_scorer(entry["scorer"], ctx)
        worst, best = entry["worst"], entry["best"]
        if worst is None:
            if scorer.unit_range is None:
                raise ValueError(f"product component {entry['scorer']!r} has no natural range: give `worst` and `best`")
            worst, best = scorer.unit_range
        parts.append((scorer, worst, best, entry["weight"]))
    return ProductScorer(parts, settings.floor)


_FACTORIES: Dict[str, Callable[[ScorerContext], Scorer]] = {
    "lipinski": _make_lipinski,
    "vina": _make_vina,
    "aizynthfinder": _make_aizynthfinder,
    "askcos": _make_askcos,
    "surrogate": _make_surrogate,
    "sa_score": _make_sa_score,
    "qed": _make_qed,
    "net_label": _make_net_label,
    "product": _make_product,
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
