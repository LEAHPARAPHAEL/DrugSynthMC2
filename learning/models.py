"""Surrogate regressors with an uncertainty: `predict(smiles) -> (mean, std, valid)`.

Models take SMILES (each kind makes its own features) and are picklable (the version store saves them with joblib):
* `rf` (this file): a random forest on Morgan count fingerprints; the std is the spread of the trees. CPU, 0.03 ms
  per molecule for 100 trees at a batch of 256 (measured 2026-12-10), against 8 ms for a playout.
* `attentivefp`, `chemberta` (`learning/neural.py`): ensembles of neural networks; the std is the spread of the members.
"""

import numpy as np

from learning.features import featurize


class Model:
    """fit(smiles, y) then predict(smiles) -> (mean, std, valid): arrays, `valid` False where RDKit rejects the SMILES
    (mean and std are 0 there)."""

    kind = ""

    def fit(self, smiles, y, weights=None, previous=None):
        """`weights`: how much each molecule counts in the loss (None = equally). `previous`: the newest stored model, which a
        network trains on from (a forest ignores it)."""
        raise NotImplementedError

    def predict(self, smiles):
        raise NotImplementedError

    def set_runtime(self, settings):
        """Take the settings that belong to where the model runs now (SurrogateConfig: devices, threads); not part of the model."""


class RfModel(Model):
    kind = "rf"

    def __init__(self, settings, seed, jobs):
        """`settings`: SurrogateConfig.rf; `jobs`: processes of the fit (0 = every CPU)."""
        self.settings, self.seed, self.jobs = settings, seed, jobs
        self.forest = None

    def fit(self, smiles, y, weights=None, previous=None):
        from sklearn.ensemble import RandomForestRegressor

        s = self.settings
        X, valid = featurize(smiles, s.radius, s.n_bits)
        self.forest = RandomForestRegressor(
            n_estimators=s.n_estimators, min_samples_leaf=s.min_samples_leaf, max_features=s.max_features,
            random_state=self.seed, n_jobs=self.jobs if self.jobs > 0 else -1).fit(
                X[valid], np.asarray(y)[valid], sample_weight=None if weights is None else np.asarray(weights)[valid])
        self.forest.n_jobs = 1                      # predictions run inside a worker process
        return self

    def predict(self, smiles):
        X, valid = featurize(smiles, self.settings.radius, self.settings.n_bits)
        mean, std = np.zeros(len(smiles)), np.zeros(len(smiles))
        if valid.any():
            per_tree = np.stack([tree.predict(X[valid]) for tree in self.forest.estimators_])
            mean[valid], std[valid] = per_tree.mean(axis=0), per_tree.std(axis=0)
        return mean, std, valid


def make_model(settings):
    """A new untrained model of `settings.kind` (a SurrogateConfig)."""
    if settings.kind == "rf":
        model = RfModel(settings.rf, settings.seed, settings.fit_jobs)
    elif settings.kind in ("attentivefp", "chemberta"):
        from learning.neural import AttentiveFpModel, ChembertaModel

        cls = AttentiveFpModel if settings.kind == "attentivefp" else ChembertaModel
        model = cls(getattr(settings, settings.kind), settings.ensemble_size, settings.seed)
    else:
        raise ValueError(f"unknown surrogate kind {settings.kind!r}")
    model.set_runtime(settings)
    return model
