"""The `surrogate` scorer: a learned model of an oracle (learning/), called on whole batches.

The model is read from the version store when the scorer is built (the newest version, or `surrogate.version`), so
a search uses ONE model version from its first to its last molecule; a worker picks up a newer version when the
next molecule builds its scorers. Reward = predicted mean -/+ `uncertainty_penalty` x spread of the ensemble.
"""

import os

from learning.store import ModelStore
from scoring.base import BATCH, Scorer
from settings.config import active

_models = {}          # (store dir, version, digest) -> model; at most the two newest per store are kept


def load_model(store, version, digest):
    key = (store.dir, version, digest)
    if key not in _models:
        for old in [k for k in _models if k[0] == store.dir][:-1]:
            del _models[old]
        _models[key] = store.load(version)
    return _models[key]


class SurrogateScorer(Scorer):
    name = "surrogate"
    kind = BATCH

    def __init__(self, protein):
        sg = active().surrogate
        self.settings = sg                         # copied: the scorer stays consistent with its parent in a pool worker
        self.maximize = sg.higher_is_better
        self.failure_value = -1e9 if self.maximize else 1e9
        self.store_dir = active().run_path(active().paths.model_dir)
        store = ModelStore(self.store_dir)
        self.version = sg.version or store.latest()
        if self.version is None:
            raise FileNotFoundError(
                f"no surrogate model in {self.store_dir}: fill the buffer and run `python -m learning.trainer --config <file>`")
        if not os.path.isdir(os.path.join(self.store_dir, f"v{self.version:06d}")):
            raise FileNotFoundError(f"surrogate version {self.version} not found in {self.store_dir}")
        self.digest = store.digest(self.version)
        meta = store.meta(self.version)
        if bool(meta.get("baseline")) != (sg.baseline == "size"):
            raise ValueError(f"surrogate v{self.version} in {self.store_dir} was trained "
                             f"{'with' if meta.get('baseline') else 'without'} the size baseline, the configuration says baseline: {sg.baseline}")
        if (meta["kind"], meta["target"]) != (sg.kind, sg.target):
            raise ValueError(f"surrogate v{self.version} in {self.store_dir} is a {meta['kind']} model of {meta['target']!r}, "
                             f"the configuration says {sg.kind} on {sg.target!r}; train a new version or fix the configuration")

    def cache_key_params(self):
        sg = self.settings
        return (self.store_dir, self.version, self.digest, sg.target, sg.baseline, sg.uncertainty_penalty)

    def predict(self, smiles):
        """(mean, std, valid) arrays for SMILES strings (what the campaign logs and acquires on)."""
        model = load_model(ModelStore(self.store_dir), self.version, self.digest)
        model.set_runtime(self.settings)
        return model.predict(smiles)

    def score_many(self, states):
        mean, std, valid = self.predict([s.to_smiles() for s in states])
        sign = 1.0 if self.maximize else -1.0
        raw = mean - sign * self.settings.uncertainty_penalty * std
        return [float(r) if v else self.failure_value for r, v in zip(raw, valid)]

    def score(self, state):
        return self.score_many([state])[0]
