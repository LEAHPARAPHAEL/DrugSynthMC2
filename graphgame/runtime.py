"""Installing the graph generator in a process: the fitted model and prior, from a disk cache or fitted once.

`configure(config)` is what `search.base.setup_process` calls (entry points and every pool worker). The model
(counts of the reference molecules, min_count) and the prior (counted on the generator's own replays, which
depend on the rules) are small JSON files in `graph.cache_dir`, named by a digest of what they were computed
from, so a changed reference file, `min_count` or rule gives a new file and a stale one is never read.
Several processes may race to create a file: each writes its own temporary file and renames it.
"""

import dataclasses
import hashlib
import json
import logging
import os

from graphgame.model import Model
from graphgame.prior import Prior
from graphgame.state import GraphState

logger = logging.getLogger(__name__)

VERSION = 3                       # bump when the model / prior computation changes (2: bridgehead nitrogen tails, start atoms; 3: charged neighbours in the environments)
_NOT_RULES = ("reference", "cache_dir", "use_prior", "shape_features", "shape_bins", "state_cache")      # graph keys that do not change the fitted files


def _digest(*parts) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part if isinstance(part, bytes) else str(part).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def _atomic(path, write):
    tmp = f"{path}.{os.getpid()}.tmp"
    write(tmp)
    os.replace(tmp, path)


def _reference_digest(path) -> str:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"graph.reference {path!r} not found: build it with `python -m preprocessing.standardize` "
            "or set graph.reference to a CSV with a `smiles` column")
    with open(path, "rb") as handle:
        return hashlib.sha1(handle.read()).hexdigest()


def load_model(graph) -> Model:
    reference = _reference_digest(graph.reference)
    path = os.path.join(graph.cache_dir, f"model_{_digest(VERSION, reference, graph.min_count)}.json")
    if os.path.isfile(path):
        return Model.from_json(path)
    logger.info("fitting the graph model on %s (min count %d)", graph.reference, graph.min_count)
    model = Model.from_csv(graph.reference, graph.min_count)
    os.makedirs(graph.cache_dir, exist_ok=True)
    _atomic(path, model.to_json)
    return model


def load_prior(graph, model, workers: int = 1) -> Prior:
    import csv
    rules = {k: v for k, v in dataclasses.asdict(graph).items() if k not in _NOT_RULES}
    key = _digest(VERSION, _reference_digest(graph.reference), graph.min_count, json.dumps(rules, sort_keys=True))
    path = os.path.join(graph.cache_dir, f"prior_{key}.json")
    if os.path.isfile(path):
        return Prior.from_json(path, graph)
    logger.info("fitting the graph prior (counted on the generator's own replays of %s)", graph.reference)
    GraphState.configure(model, graph)
    with open(graph.reference, newline="") as handle:
        smiles = [row["smiles"] for row in csv.DictReader(handle)]
    prior = Prior.fit(model, graph, smiles, workers=workers)
    os.makedirs(graph.cache_dir, exist_ok=True)
    _atomic(path, prior.to_json)
    return prior


def configure(config):
    """Install the graph generator (rules + model + prior) according to `config.graph`."""
    graph = config.graph
    model = load_model(graph)
    prior = load_prior(graph, model, workers=max(1, min(os.cpu_count() or 1, 8))) if graph.use_prior else None
    GraphState.configure(model, graph, prior)
