"""Surrogate regressors with an uncertainty: `predict(X) -> (mean, std)`.

Two kinds, both scikit-learn (no GPU, picklable, fast on a batch; measured 2026-12-10: 0.03 ms per molecule for
100 trees, 0.007 ms per network at a batch of 256, against 8 ms for a playout):
* `rf`: a random forest; the std is the spread of the trees.
* `mlp`: an ensemble of `ensemble_size` small networks with different seeds; the std is the spread of the members.
"""

import numpy as np


class Model:
    """fit(X, y) then predict(X) -> (mean, std) arrays; instances are picklable."""

    kind = ""

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


class RfModel(Model):
    kind = "rf"

    def __init__(self, settings, seed, jobs):
        """`settings`: SurrogateConfig.rf; `jobs`: processes of the fit (0 = every CPU)."""
        self.settings, self.seed, self.jobs = settings, seed, jobs
        self.forest = None

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestRegressor

        s = self.settings
        self.forest = RandomForestRegressor(
            n_estimators=s.n_estimators, min_samples_leaf=s.min_samples_leaf, max_features=s.max_features,
            random_state=self.seed, n_jobs=self.jobs if self.jobs > 0 else -1).fit(X, y)
        self.forest.n_jobs = 1                      # predictions run inside a worker process
        return self

    def predict(self, X):
        per_tree = np.stack([tree.predict(X) for tree in self.forest.estimators_])
        return per_tree.mean(axis=0), per_tree.std(axis=0)


class MlpEnsemble(Model):
    kind = "mlp"

    def __init__(self, settings, size, seed):
        """`settings`: SurrogateConfig.mlp; `size`: number of networks."""
        self.settings, self.size, self.seed = settings, size, seed
        self.members = []
        self.y_mean, self.y_std = 0.0, 1.0

    @staticmethod
    def _inputs(X):
        return np.log1p(X)                           # fingerprint counts, compressed

    def fit(self, X, y):
        from sklearn.neural_network import MLPRegressor

        s = self.settings
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y)) or 1.0
        target, inputs = (np.asarray(y) - self.y_mean) / self.y_std, self._inputs(X)
        self.members = [
            MLPRegressor(hidden_layer_sizes=tuple(s.hidden), max_iter=s.max_iter, learning_rate_init=s.learning_rate,
                         alpha=s.weight_decay, early_stopping=s.early_stopping, n_iter_no_change=s.patience,
                         random_state=self.seed + i).fit(inputs, target)
            for i in range(self.size)]
        return self

    def predict(self, X):
        inputs = self._inputs(X)
        per_member = np.stack([m.predict(inputs) for m in self.members]) * self.y_std + self.y_mean
        return per_member.mean(axis=0), per_member.std(axis=0)


def make_model(settings):
    """A new untrained model of `settings.kind` (a SurrogateConfig)."""
    if settings.kind == "rf":
        return RfModel(settings.rf, settings.seed, settings.fit_jobs)
    if settings.kind == "mlp":
        return MlpEnsemble(settings.mlp, settings.ensemble_size, settings.seed)
    raise ValueError(f"unknown surrogate kind {settings.kind!r}")
