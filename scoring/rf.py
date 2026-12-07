"""Random-forest binding scorer: pChEMBL predicted from Morgan count fingerprints (higher = stronger binder).

Ligand-based and trained on measured ligands of the target (`rf.training_file`), so it knows nothing about
the pocket and is only reliable close to its training molecules; the benchmark in
evaluation/surrogates/CLAUDE.md found the generator's molecules far from the ChEMBL ligands of the
androgen receptor (median nearest-neighbour Tanimoto 0.23). Use it for ranking, not as a measurement.
"""

import hashlib
import logging
import os

import numpy as np

from scoring.base import Scorer
from settings.config import active
from utils.smiles_utils import parse_smiles

logger = logging.getLogger(__name__)

INVALID_RF_SCORE = 0.0       # pChEMBL of a molecule RDKit rejects: no binder at all (never a real prediction)

# One fitted forest per process and setting (scorers are rebuilt for every molecule and must stay picklable).
_models = {}


def _file_digest(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _training_path(settings, protein):
    return settings.training_file.replace("{protein}", protein or "")


def fingerprint(mol, radius, n_bits, _generators={}):
    from rdkit.Chem import rdFingerprintGenerator

    gen = _generators.get((radius, n_bits))
    if gen is None:
        gen = _generators[(radius, n_bits)] = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)


def _training_set(settings, path):
    import csv

    smiles, values = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for column in (settings.smiles_column, settings.value_column):
            if column not in (reader.fieldnames or []):
                raise ValueError(f"rf: column {column!r} not in {path} (columns: {reader.fieldnames})")
        for row in reader:
            mol = parse_smiles(row[settings.smiles_column])
            try:
                value = float(row[settings.value_column])
            except ValueError:
                continue
            if mol is not None and np.isfinite(value):
                smiles.append(mol)
                values.append(value)
    if len(smiles) < 10:
        raise ValueError(f"rf: only {len(smiles)} usable training rows in {path}")
    return np.array([fingerprint(m, settings.radius, settings.n_bits) for m in smiles]), np.array(values)


def _cache_file(settings, key):
    digest = hashlib.sha1(repr(key).encode()).hexdigest()[:16]
    return os.path.join(settings.cache_dir, f"rf_{digest}.joblib")


def get_model(protein, settings=None):
    """The fitted forest for `protein`: from this process's memo, else from `rf.cache_dir`, else fitted
    on `rf.training_file` (and saved there)."""
    settings = settings or active().rf
    path = _training_path(settings, protein)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"random-forest training file not found: {path} (rf.training_file, protein {protein!r}); "
            "one CSV with a SMILES column and a pChEMBL column, e.g. made by "
            "`python -m evaluation.surrogates.finetune.data`")
    key = (os.path.abspath(path), _file_digest(path), settings.radius, settings.n_bits, settings.n_estimators,
           settings.min_samples_leaf, settings.max_features, settings.seed, settings.smiles_column, settings.value_column)
    if key in _models:
        return _models[key]
    import joblib

    saved = _cache_file(settings, key) if settings.cache_dir else None
    model = None
    if saved and os.path.isfile(saved):
        try:
            model = joblib.load(saved)
            logger.info(f"Loaded the random-forest scorer from {saved}")
        except Exception:
            logger.exception(f"Could not read {saved}; fitting again")
    if model is None:
        from sklearn.ensemble import RandomForestRegressor

        x, y = _training_set(settings, path)
        logger.info(f"Fitting the random-forest scorer on {len(y)} ligands of {path} (one time: "
                    f"{settings.n_estimators} trees, max_features {settings.max_features})")
        model = RandomForestRegressor(
            n_estimators=settings.n_estimators, min_samples_leaf=settings.min_samples_leaf,
            max_features=settings.max_features, random_state=settings.seed,
            n_jobs=settings.fit_jobs if settings.fit_jobs > 0 else -1)
        model.fit(x, y)
        model.n_jobs = 1                      # predictions: one molecule at a time, in a process of a pool
        if saved:
            os.makedirs(settings.cache_dir, exist_ok=True)
            tmp = f"{saved}.{os.getpid()}.tmp"
            joblib.dump(model, tmp, compress=3)
            os.replace(tmp, saved)
    model.n_jobs = 1
    _models[key] = model
    return model


class RfScorer(Scorer):
    """Predicted pChEMBL of the molecule (higher = better). Needs `scikit-learn` and the training file."""

    name = "rf"
    maximize = True
    cheap = False            # a prediction costs about 10-30 ms (300 trees): worth the cache and the pool
    parallel_safe = True

    def __init__(self, protein):
        if not protein:
            raise ValueError("the 'rf' scorer needs a protein (it picks rf.training_file)")
        self.protein = protein
        get_model(protein)       # a missing training file or scikit-learn is a configuration error: fail now, not mid-search

    def cache_key_params(self):
        settings = active().rf
        path = _training_path(settings, self.protein)
        digest = _file_digest(path) if os.path.isfile(path) else None
        return (digest, settings.radius, settings.n_bits, settings.n_estimators, settings.min_samples_leaf,
                settings.seed, settings.smiles_column, settings.value_column)

    def score(self, state) -> float:
        mol = parse_smiles(state.to_smiles())
        if mol is None:
            return INVALID_RF_SCORE
        settings = active().rf
        model = get_model(self.protein, settings)
        return float(model.predict(fingerprint(mol, settings.radius, settings.n_bits)[None, :])[0])
