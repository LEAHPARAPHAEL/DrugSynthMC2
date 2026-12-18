"""learning/ (features, models, store, buffer, trainer) and the `surrogate` scorer built on it."""

import pickle

import numpy as np
import pytest

pytest.importorskip("sklearn")

from learning.buffer import Buffer, canonical
from learning.features import featurize
from learning.models import make_model
from learning.store import ModelStore
from learning.trainer import evaluate, is_holdout, train
from scoring.cache import ScoreCache
from scoring.surrogate import SurrogateScorer
from settings.config import Config, activate

SMILES = ["C" * n for n in range(2, 16)] + ["C" * n + "O" for n in range(1, 14)] + ["c1ccccc1" + "C" * n for n in range(10)]


class Smiles:
    def __init__(self, smiles):
        self.smiles = smiles

    def to_smiles(self):
        return self.smiles


def config_in(tmp_path, **surrogate):
    base = {"kind": "rf", "rf": {"n_estimators": 20}, "min_train": 5, "holdout_fraction": 0.2}
    base.update(surrogate)
    return Config(paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models")}, surrogate=base)


def filled_buffer(config):
    buffer = Buffer(config.paths.buffer_dir)
    for s in SMILES:
        buffer.add(s, {config.surrogate.target: 4 + len(s) / 4})
    return buffer


# ---------------------------------------------------------------------------------- features
def test_featurize_counts_and_flags_invalid_smiles():
    X, valid = featurize(["CCO", "not a smiles", "c1ccccc1"], 2, 64)
    assert X.shape == (3, 64) and list(valid) == [True, False, True]
    assert X[0].sum() > 0 and X[1].sum() == 0
    X2, _ = featurize(["OCC"], 2, 64)
    assert np.array_equal(X[0], X2[0])                         # spelling does not matter


# ------------------------------------------------------------------------------------ models
NETWORKS = {"attentivefp": {"hidden_channels": 24, "num_layers": 2, "epochs": 80, "patience": 15, "learning_rate": 0.005, "batch_size": 16},
            "chemberta": {"epochs": 12, "patience": 6, "learning_rate": 0.002, "batch_size": 16}}


def pretrained_or_skip(kind):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric" if kind == "attentivefp" else "transformers")
    if kind == "chemberta":
        from transformers import AutoConfig

        try:
            AutoConfig.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
        except OSError:
            pytest.skip("the pretrained ChemBERTa weights are not in the local Hugging Face cache")


@pytest.mark.parametrize("kind", ["rf", "attentivefp", "chemberta"])
def test_models_learn_a_size_signal_and_report_a_spread(tmp_path, kind):
    if kind != "rf":
        pretrained_or_skip(kind)
    config = config_in(tmp_path, kind=kind, ensemble_size=2, device="cpu", **({kind: NETWORKS[kind]} if kind != "rf" else {}))
    y = np.array([4 + len(s) / 4 for s in SMILES])
    model = make_model(config.surrogate).fit(SMILES, y)
    mean, std, valid = model.predict(SMILES + ["not a smiles"])
    assert mean.shape == std.shape == valid.shape == (len(SMILES) + 1,) and (std >= 0).all()
    assert valid[:-1].all() and not valid[-1] and mean[-1] == std[-1] == 0.0
    assert np.corrcoef(mean[:-1], y)[0, 1] > (0.9 if kind == "rf" else 0.7)
    if kind != "rf":
        assert std[:-1].max() > 0                              # the members of the ensemble differ
    again = pickle.loads(pickle.dumps(model))
    assert again.predict(SMILES)[0] == pytest.approx(mean[:-1], abs=1e-4)


def test_a_network_predicts_the_same_for_every_spelling_of_a_molecule(tmp_path):
    pretrained_or_skip("chemberta")
    config = config_in(tmp_path, kind="chemberta", ensemble_size=1, device="cpu", chemberta=NETWORKS["chemberta"])
    model = make_model(config.surrogate).fit(SMILES, np.array([4 + len(s) / 4 for s in SMILES]))
    a, b = model.predict(["OCC", "c1ccccc1CCO"])[0], model.predict(["C(C)O", "OCCc1ccccc1"])[0]
    assert a == pytest.approx(b)                                # canonical SMILES go to the tokenizer (the buffer stores them too)


def test_network_runtime_settings_do_not_touch_the_weights(tmp_path):
    pretrained_or_skip("attentivefp")
    config = config_in(tmp_path, kind="attentivefp", ensemble_size=1, device="cpu", attentivefp=NETWORKS["attentivefp"])
    model = make_model(config.surrogate).fit(SMILES, np.array([4 + len(s) / 4 for s in SMILES]))
    before = model.predict(SMILES[:5])[0]
    model.set_runtime(config_in(tmp_path, predict_threads=2, predict_device="cpu").surrogate)
    assert model.predict(SMILES[:5])[0] == pytest.approx(before)


# ------------------------------------------------------------------------------------ store
def test_store_versions_latest_and_digest(tmp_path):
    store = ModelStore(str(tmp_path / "m"))
    assert store.latest() is None
    v1 = store.save({"a": 1}, {"note": "one"})
    v2 = store.save({"a": 2}, {"note": "two"})
    assert (v1, v2, store.latest()) == (1, 2, 2)
    assert store.load(1) == {"a": 1} and store.meta(2)["note"] == "two"
    assert store.digest(1) != store.digest(2) and len(store.digest(1)) == 12


# ----------------------------------------------------------------------------------- buffer
def test_buffer_canonicalizes_merges_and_survives_reopening(tmp_path):
    buffer = Buffer(str(tmp_path))
    assert buffer.add("OCC", {"a": 1.0}, round=1, source="x")
    assert buffer.add("C(C)O", {"b": 2.0})                     # same molecule: merged into the row
    assert not buffer.add("not a smiles", {"a": 1.0}) and not buffer.add("CCO", {"a": float("nan")})
    assert len(buffer) == 1 and "CCO" in buffer and canonical("OCC") == "CCO"
    buffer.close()
    again = Buffer(str(tmp_path))
    assert len(again) == 1
    smiles, y, _ = again.table("b")
    assert smiles == ["CCO"] and list(y) == [2.0]


def test_buffer_import_csv_is_idempotent(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text("smi,val\nCCO,5.0\nCCC,6.0\nbad,7.0\n")
    buffer = Buffer(str(tmp_path / "b"))
    assert buffer.import_csv(str(csv), "smi", "val", "pchembl") == 2
    assert buffer.import_csv(str(csv), "smi", "val", "pchembl") == 0
    assert len(buffer) == 2


# ---------------------------------------------------------------------------------- trainer
def test_holdout_is_stable_and_metrics_are_sane():
    assert is_holdout("CCO", 0.3) == is_holdout("CCO", 0.3)
    share = np.mean([is_holdout(s, 0.25) for s in SMILES * 1 + [f"C{'C' * i}N" for i in range(200)]])
    assert 0.1 < share < 0.4
    y = np.arange(20.0)
    m = evaluate(y, y + 0.1)
    assert m["spearman"] == pytest.approx(1.0) and m["top10_overlap"] == 1.0
    assert evaluate(y[:2], y[:2]) == {}


def test_train_saves_a_version_with_metrics(tmp_path):
    config = config_in(tmp_path)
    buffer = filled_buffer(config)
    version, meta = train(config, buffer)
    assert meta["run"] == "default" and ModelStore(config.paths.model_dir).meta(1)["run"] == "default"
    assert version == 1 and meta["n_train"] + meta["n_holdout"] <= len(SMILES) and meta["target"] == "pchembl"
    assert ModelStore(config.paths.model_dir).latest() == 1
    assert train(config, buffer)[0] == 2                        # every fit is a new version


def test_train_window_keeps_the_newest_rounds(tmp_path):
    config = config_in(tmp_path, window_rounds=2, holdout_fraction=0.0)
    buffer = Buffer(config.paths.buffer_dir)
    for i, s in enumerate(SMILES):
        buffer.add(s, {config.surrogate.target: 4 + len(s) / 4}, round=i % 4)
    _, meta = train(config, buffer)
    in_rounds = sum(1 for i in range(len(SMILES)) if i % 4 >= 2)           # rounds 2 and 3 of 0..3
    assert meta["n_train"] == in_rounds and meta["n_labelled"] == len(SMILES) and meta["window_rounds"] == 2
    wide = config_in(tmp_path, window_rounds=0, holdout_fraction=0.0)
    assert train(wide, buffer)[1]["n_train"] == len(SMILES)
    with pytest.raises(ValueError):
        config_in(tmp_path, window_rounds=-1)


def test_a_warm_start_continues_from_the_stored_version(tmp_path):
    pretrained_or_skip("attentivefp")
    net = dict(NETWORKS["attentivefp"], epochs=3, patience=3)
    config = config_in(tmp_path, kind="attentivefp", ensemble_size=1, device="cpu", attentivefp=net, warm_start=True, holdout_fraction=0.0)
    buffer = filled_buffer(config)
    v1, meta1 = train(config, buffer)
    assert meta1["warm_start"] is False                          # nothing stored yet: from scratch
    v2, meta2 = train(config, buffer)
    assert meta2["warm_start"] is True
    store = ModelStore(config.paths.model_dir)
    first, second = store.load(v1), store.load(v2)
    assert (second.y_mean, second.y_std) == (first.y_mean, first.y_std)      # the output scale is the previous one
    scratch = config_in(tmp_path, kind="attentivefp", ensemble_size=1, device="cpu", attentivefp=net, holdout_fraction=0.0)
    assert train(scratch, buffer)[1]["warm_start"] is False
    with pytest.raises(ValueError):
        config_in(tmp_path, kind="rf", warm_start=True)


def test_members_train_on_their_own_bags_and_in_parallel(tmp_path):
    pretrained_or_skip("attentivefp")
    from learning.neural import in_bag

    shares = [np.mean([in_bag(s, m, 0.7) for s in SMILES * 20]) for m in range(3)]
    assert all(0.55 < x < 0.85 for x in shares) and in_bag("CC", 1, 1.0)
    assert in_bag("CCO", 2, 0.5) == in_bag("CCO", 2, 0.5) and any(in_bag(s, 0, 0.5) != in_bag(s, 1, 0.5) for s in SMILES)
    net = dict(NETWORKS["attentivefp"], epochs=6, patience=6)
    common = dict(kind="attentivefp", ensemble_size=3, device="cpu", attentivefp=net, holdout_fraction=0.0, member_fraction=0.7)
    buffer = filled_buffer(config_in(tmp_path, **common))
    _, serial = train(config_in(tmp_path / "a", **common), buffer)
    _, parallel = train(config_in(tmp_path / "b", member_jobs=3, **common), buffer)
    assert serial["bag_sizes"] == parallel["bag_sizes"] and len(set(serial["bag_sizes"])) >= 1
    assert max(serial["bag_sizes"]) < serial["n_train"]                        # every member sees a part of the molecules
    sa = ModelStore(str(tmp_path / "a" / "models")); sb = ModelStore(str(tmp_path / "b" / "models"))
    ma, mb = sa.load(1), sb.load(1)
    pa, sda, _ = ma.predict(SMILES)
    pb, sdb, _ = mb.predict(SMILES)
    assert len(mb.states) == 3 and sda.max() > 0 and np.corrcoef(pa, pb)[0, 1] > 0.9      # members differ, processes give the same model
    with pytest.raises(ValueError):
        config_in(tmp_path, kind="rf", member_fraction=0.5)


def test_train_refuses_too_little_data(tmp_path):
    config = config_in(tmp_path, min_train=100)
    with pytest.raises(ValueError, match="min_train"):
        train(config, filled_buffer(config))


# ----------------------------------------------------------------------------- the scorer
@pytest.fixture
def scorer(tmp_path):
    config = config_in(tmp_path, uncertainty_penalty=0.5)
    activate(config)
    train(config, filled_buffer(config))
    return SurrogateScorer("ar")


def test_surrogate_scores_batches_and_fails_on_invalid_smiles(scorer):
    states = [Smiles("C" * 3), Smiles("C" * 14), Smiles("not a smiles")]
    small, big, bad = scorer.score_many(states)
    assert big > small and bad == scorer.failure_value and scorer.is_failure(bad)
    assert scorer.score(states[0]) == pytest.approx(small)
    mean, std, valid = scorer.predict(["C" * 14, "xx"])
    assert list(valid) == [True, False] and std[0] >= 0
    assert big == pytest.approx(mean[0] - 0.5 * std[0])        # reward = mean - penalty * std


def test_surrogate_cache_key_follows_the_model_version(tmp_path):
    config = config_in(tmp_path)
    activate(config)
    buffer = filled_buffer(config)
    train(config, buffer)
    key1 = SurrogateScorer("ar").cache_key_params()
    train(config, buffer)
    key2 = SurrogateScorer("ar").cache_key_params()
    assert key1 != key2 and key2[1] == 2
    pinned = config_in(tmp_path, version=1)
    activate(pinned)
    assert SurrogateScorer("ar").cache_key_params() == key1
    cache = ScoreCache()
    assert cache.score_many(SurrogateScorer("ar"), [Smiles("CCCC")] * 2)[0] == cache.score_many(SurrogateScorer("ar"), [Smiles("CCCC")])[0]


def test_surrogate_errors_are_loud(tmp_path):
    config = config_in(tmp_path)
    activate(config)
    with pytest.raises(FileNotFoundError, match="no surrogate model"):
        SurrogateScorer("ar")
    train(config, filled_buffer(config))
    activate(config_in(tmp_path, version=9))
    with pytest.raises(FileNotFoundError, match="version 9"):
        SurrogateScorer("ar")
    activate(config_in(tmp_path, kind="attentivefp"))
    with pytest.raises(ValueError, match="is a rf model"):
        SurrogateScorer("ar")


def test_surrogate_pickles(scorer):
    again = pickle.loads(pickle.dumps(scorer))
    assert again.score(Smiles("CCCCC")) == pytest.approx(scorer.score(Smiles("CCCCC")))
