"""ASKCOS retrosynthesis score (lower = more synthesizable), through the HTTP API of
a self-hosted ASKCOS v2 server (endpoint /api/tree-search/mcts/call-sync-without-token).

Score: 0.0 if the tree search found at least one pathway to buyable compounds
(`result.stats.total_paths > 0`), 1.0 if it found none, 1000.0 if the call failed
(server down, HTTP error, unreadable answer). It is binary on purpose: of the
response only `result.stats.total_paths` / `first_path_time` are documented (by
the server's example script); a finer score (route length / plausibility) needs
the `paths` part of a real response. Use `tie_break: lipinski` (or a higher level
with another scorer) so the many equal scores are still ordered.
"""

import json
import logging
import urllib.error
import urllib.request

from scoring.base import FAILED_SYNTHESIS_SCORE, UNSOLVED_SYNTHESIS_SCORE, Scorer
from settings.config import active

logger = logging.getLogger(__name__)

MCTS_PATH = "/api/tree-search/mcts/call-sync-without-token"


def build_query(smiles, expansion_time, max_depth, max_iterations, retro_model):
    """The request body of the server's example script (examples/mcts_query.py),
    with the knobs of this scorer substituted. `return_first` stops the search at
    the first pathway: we only need to know whether one exists."""
    return {
        "smiles": smiles,
        "expand_one_options": {
            "template_max_count": 100,
            "template_max_cum_prob": 0.995,
            "banned_chemicals": [],
            "banned_reactions": [],
            "retro_backend_options": [{
                "retro_backend": "template_relevance",
                "retro_model_name": retro_model,
                "max_num_templates": 100,
                "max_cum_prob": 0.995,
                "attribute_filter": [],
            }],
            "use_fast_filter": True,
            "filter_threshold": 0.75,
            "cluster_precursors": False,
            "cluster_setting": {
                "feature": "original", "cluster_method": "hdbscan", "fp_type": "morgan",
                "fp_length": 512, "fp_radius": 1, "classification_threshold": 0.2,
            },
            "extract_template": False,
            "return_reacting_atoms": False,
            "selectivity_check": False,
        },
        "build_tree_options": {
            "expansion_time": expansion_time,
            "max_branching": 25,
            "max_depth": max_depth,
            "max_iterations": max_iterations,
            "exploration_weight": 1,
            "return_first": True,
        },
        "enumerate_paths_options": {
            "path_format": "json",
            "json_format": "nodelink",
            "sorting_metric": "plausibility",
            "validate_paths": True,
            "score_trees": False,
            "cluster_trees": False,
            "cluster_method": "hdbscan",
            "min_samples": 5,
            "min_cluster_size": 5,
            "paths_only": False,
            "max_paths": 200,
        },
    }


class AskcosScorer(Scorer):
    """0.0 = a pathway to buyables was found, 1.0 = none found, 1000.0 = the call failed."""

    name = "askcos"
    maximize = False
    cheap = False
    parallel_safe = True  # plain HTTP client; the server decides how many requests it runs at once
    failure_value = FAILED_SYNTHESIS_SCORE
    unit_range = (1.0, 0.0)                          # no route -> 0, a route -> 1

    def __init__(self, url=None, expansion_time=None, max_depth=None, max_iterations=None,
                 retro_model=None, http_margin=None):
        """Every setting not given comes from the `askcos` section of the active config.
        The values are kept on the scorer (not read at call time), so a pool worker uses
        the very values of the parent."""
        settings = active().askcos
        pick = lambda value, default: default if value is None else value
        self.url = pick(url, settings.url).rstrip("/")
        self.expansion_time = pick(expansion_time, settings.expansion_time)
        self.max_depth = pick(max_depth, settings.max_depth)
        self.max_iterations = pick(max_iterations, settings.max_iterations)
        self.retro_model = pick(retro_model, settings.retro_model)
        self.http_margin = pick(http_margin, settings.http_margin)

    def cache_key_params(self):
        return (self.url, self.retro_model, self.expansion_time, self.max_depth, self.max_iterations)

    def score(self, state) -> float:
        try:
            return self._solve(state.to_smiles())
        except Exception as exc:  # server down, HTTP error, timeout, unreadable answer
            logger.warning("ASKCOS call failed (%s): %s", type(exc).__name__, exc)
            return FAILED_SYNTHESIS_SCORE

    def _solve(self, smiles):
        query = build_query(smiles, self.expansion_time, self.max_depth, self.max_iterations, self.retro_model)
        request = urllib.request.Request(
            self.url + MCTS_PATH,
            data=json.dumps(query).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.expansion_time + self.http_margin) as response:
            body = json.loads(response.read().decode("utf-8"))
        total_paths = body["result"]["stats"]["total_paths"]
        return 0.0 if total_paths > 0 else UNSOLVED_SYNTHESIS_SCORE
