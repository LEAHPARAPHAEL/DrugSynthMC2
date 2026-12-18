"""The one-network version of PUCT (`net.outcome: oracle`, scorer `net_label`): the finished state as a sample, the oracle outcome attached
at training time, windows and exposure of the training, the label head as a scorer, and a two-round campaign with a fake oracle."""

import os

import numpy as np
import pytest

from scoring import registry
from settings.config import Config

from test_graph_integration import graph_config, graph_dir, REFERENCE  # noqa: F401  (fixtures)
from test_puct import puct_config, run

pytestmark = pytest.mark.skipif(not os.path.isfile(REFERENCE), reason="data/drugs/standardized.csv missing")
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

COMPONENTS = [{"scorer": "net_label"}, {"scorer": "sa_score", "worst": 6, "best": 1}, {"scorer": "qed", "worst": 0.1, "best": 0.8}]
SMALL = {"hidden_channels": 16, "num_layers": 2, "head_hidden": 16, "hash_buckets": 256, "move_dim": 8, "epochs": 3, "min_samples": 20,
         "batch_size": 16, "validation_fraction": 0.4}


def single(graph_config, tmp_path, net=None, puct=None, **kw):
    """A configuration of the one-network version: episodes, no rollouts, the oracle outcome, a fake label column."""
    puct = {"play": "episode", "rollout": "none", "simulations": 6, "batch": 3, "record_nodes": 6, **(puct or {})}
    net = {"use": True, "outcome": "oracle", "heads": "per_target", "value_target": "outcome", "pretrain": False, "label_range": [0, 6],
           **SMALL, **(net or {})}
    paths = {"net_dir": str(tmp_path / "net"), "buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models"), **kw.pop("paths", {})}
    return graph_config(algorithm="puct", puct={"scorer": "product", **puct}, net=net, product={"components": COMPONENTS, "floor": 0.05},
                        harvest=6, seed=1, surrogate={"target": "fake_target", "maximize": True}, paths=paths, **kw)


# ------------------------------------------------------------------------------------------------ configuration
def test_configuration_rules():
    base = dict(generator="graph", algorithm="puct", surrogate={"target": "fake_target", "maximize": True},
                puct={"scorer": "product", "play": "episode", "rollout": "none"})
    net = {"use": True, "outcome": "oracle", "heads": "per_target", "value_target": "outcome", "pretrain": False}
    good = Config(**base, net=net, product={"components": COMPONENTS})
    assert good.outcome_components() == [("fake_target", 0.0, 1.0, 1.0), ("sa_score", 6.0, 1.0, 1.0), ("qed", 0.1, 0.8, 1.0)]
    assert good.used_scorers() == {"net_label", "sa_score", "qed"}
    assert good.fingerprint() != Config(**base, net={**net, "label_range": [0, 5]}, product={"components": COMPONENTS}).fingerprint()
    for bad in ({"heads": "single"}, {"value_target": "best"}, {"pretrain": True}, {"label_range": [1, 1]}, {"recency": 0.7},
                {"epoch_fraction": 1.5}, {"window_rounds": -1}, {"outcome": "both"}):
        with pytest.raises(ValueError):
            Config(**base, net={**net, **bad}, product={"components": COMPONENTS})
    with pytest.raises(ValueError):                                             # no round 0 is only possible without anything to pre-train
        Config(**base, net={"use": True, "pretrain": False}, product={"components": COMPONENTS[1:]}, campaign={"bootstrap_molecules": 0})
    Config(**base, net=net, product={"components": COMPONENTS}, campaign={"bootstrap_molecules": 0})
    with pytest.raises(ValueError):                                             # net_label needs the oracle outcome
        Config(**base, net={"use": True}, product={"components": COMPONENTS})
    with pytest.raises(ValueError):                                             # one net_label, and nothing without a stored label
        Config(**base, net=net, product={"components": COMPONENTS[1:]})
    with pytest.raises(ValueError):
        Config(**base, net=net, product={"components": COMPONENTS + [{"scorer": "lipinski"}]})
    with pytest.raises(ValueError):                                             # one trajectory = one outcome: episodes only
        Config(**{**base, "puct": {"scorer": "product", "rollout": "none"}}, net=net, product={"components": COMPONENTS})


def test_the_default_file_and_the_example_load():
    from settings.config import find_config
    assert Config.from_yaml(find_config("campaign_alphazero_single")).net.outcome == "oracle"


# ------------------------------------------------------------------------------------------------ outcomes and samples
def test_outcome_vectors():
    from learning.rewards import outcome_vectors
    comps = [("lab", 0.0, 10.0, 1.0), ("sa_score", 6.0, 1.0, 2.0)]
    rows = [{"values": {"lab": 5.0, "sa_score": 3.5}}, {"values": {"lab": 20.0, "sa_score": 6.0}}, {"values": {"lab": 1.0}}, None]
    out = outcome_vectors(comps, 0.1, rows)
    assert out[0] == pytest.approx([0.5 * 0.5 ** 2, 0.5, 0.5])
    assert out[1] == pytest.approx([1.0 * 0.1 ** 2, 1.0, 0.1])                  # clipped, floored, the weight acts on the product only
    assert np.isnan(out[2]).all() and np.isnan(out[3]).all()


def store_untrained_net(config):
    """The untrained network the campaign stores at its start (`net_label` needs one before the first search)."""
    from learning import netpolicy
    from learning.store import ModelStore
    from search.base import setup_process

    setup_process(config)
    ModelStore(config.run_path(config.paths.net_dir)).save(netpolicy.initial_model(config), {"untrained": True})
    netpolicy._loaded.clear()


def episode_samples(config, seeds):
    samples = []
    for seed in seeds:
        search, _ = run(config, seed=seed)
        samples += [dict(s, round=1) for s in search.samples]
    return samples


def test_an_episode_records_positions_and_its_finished_state_without_an_outcome(graph_config, tmp_path):
    config = single(graph_config, tmp_path)
    store_untrained_net(config)
    search, state = run(config)
    samples = search.samples
    finals = {s["final"] for s in samples}
    assert len(finals) == 1 and all(np.isnan(s["v_out"]).all() for s in samples)
    terminal = [s for s in samples if len(s["beta"]) == 0]
    assert len(terminal) == 1 and terminal[0]["visits"] == 0 and terminal[0]["ids"].shape == (0, 3)
    assert 1 < len(samples) <= 6 + 1                                                # record_nodes positions + the finished state
    assert all(len(s["target"]) >= 2 for s in samples if len(s["beta"]))


def test_a_finished_state_and_unlabelled_samples_train_the_value_heads_only(graph_config, tmp_path):
    from learning import netpolicy
    from learning.buffer import Buffer, canonical
    config = single(graph_config, tmp_path)
    store_untrained_net(config)
    samples = episode_samples(config, range(8))
    buffer = Buffer(str(tmp_path / "buf"))
    finals = sorted({s["final"] for s in samples})
    for f in finals[::2]:                                                            # half of the molecules are labelled
        n = sum(1 for a in __import__("rdkit.Chem", fromlist=["x"]).MolFromSmiles(f).GetAtoms() if a.GetSymbol() == "N")
        buffer.add(f, {"fake_target": float(n), "sa_score": 3.0, "qed": 0.5}, 1, "round1:result")
    found = netpolicy.attach_outcomes(config, samples, buffer)
    assert found["finals"] == len(finals) and found["labelled"] == len(finals[::2])
    labelled = [s for s in samples if np.isfinite(s["v_out"][0])]
    assert labelled and len(labelled) < len(samples)
    assert all(s["v_out"].shape == (4,) for s in labelled)                          # product, label, SA, QED
    model, meta = netpolicy.train(config, samples)
    assert model is not None, meta
    assert meta["outcome"] == "oracle" and 0 < meta["labelled_samples"] < len(samples)
    assert meta["exposure"] > 0 and meta["outcome_exposure"] > meta["exposure"]     # an outcome is carried by several samples
    low, high = meta["outcome_exposure_range"]
    assert low <= meta["outcome_exposure"] <= high
    assert np.isfinite(meta["val_value_mse"]) and meta["heads"] == ["product", "0:net_label", "1:sa_score", "2:qed"]


def test_draws_give_every_outcome_the_same_share():
    from learning.netpolicy import _draw_weights
    samples = [{"final": "A"}] * 4 + [{"final": "B"}] + [{"final": "C"}] * 2 + [{}]
    w = _draw_weights(samples, list(range(len(samples))))
    assert w[:4] == pytest.approx([0.25] * 4) and w[4] == 1.0 and w[5:7] == pytest.approx([0.5, 0.5]) and w[7] == 1.0
    assert _draw_weights([{"final": "A"}, {"final": "B"}], [0, 1]) is None               # all alike: a permutation


def test_the_untrained_network_is_used_like_any_other_version(graph_config, tmp_path):
    from learning.netpolicy import initial_model, head_names
    from scoring.netlabel import NetLabelScorer

    config = single(graph_config, tmp_path)
    store_untrained_net(config)
    assert not initial_model(config).trained and initial_model(config).head_names == head_names(config)
    search, state = run(config)
    assert search.net is not None and search.net_version == 1 and state.terminal()       # round 1 searches WITH it
    assert search.stats["decisions"] > 3 and search.stats["net_calls"] > 0 and search.best is not None
    assert NetLabelScorer().score_many([state]) == [0.5]                                  # every value head says 0.5
    _, v = initial_model(config).infer([state], [np.zeros((0, 3), dtype=np.int64)])
    assert np.allclose(v, 0.5)


def test_the_first_training_does_not_start_from_the_untrained_weights(graph_config, tmp_path):
    from learning import netpolicy
    from learning.buffer import Buffer

    config = single(graph_config, tmp_path)
    store_untrained_net(config)
    samples = episode_samples(config, range(8))
    buffer = Buffer(str(tmp_path / "buf"))
    for f in sorted({s["final"] for s in samples}):
        buffer.add(f, {"fake_target": 4.0, "sa_score": 3.0, "qed": 0.5}, 1, "x")
    netpolicy.attach_outcomes(config, samples, buffer)
    model, meta = netpolicy.train(config, samples, netpolicy.initial_model(config))
    assert meta["warm_start"] is False and model.trained
    model2, meta2 = netpolicy.train(config, samples, model)
    assert meta2["warm_start"] is True                                                    # later trainings continue from the previous version


def test_the_window_keeps_the_newest_rounds(tmp_path):
    from learning.netpolicy import load_samples, save_samples
    for r in (0, 1, 2, 4):
        save_samples(str(tmp_path), r, [{"x": r}] * 3)
    assert len(load_samples(str(tmp_path))) == 12
    assert {s["round"] for s in load_samples(str(tmp_path), rounds=2)} == {4}                    # rounds 4 and 3 (3 has no file)
    assert {s["round"] for s in load_samples(str(tmp_path), rounds=3)} == {2, 4}
    assert len(load_samples(str(tmp_path), window=5)) == 5


# ------------------------------------------------------------------------------------------------ the label head as a scorer
def test_the_label_head_scores_finished_molecules(graph_config, tmp_path):
    from learning import netpolicy
    from learning.buffer import Buffer
    from learning.store import ModelStore
    from scoring.cache import ScoreCache
    from scoring.netlabel import NetLabelScorer
    from search.base import setup_process

    config = single(graph_config, tmp_path)
    setup_process(config)
    with pytest.raises(FileNotFoundError):
        NetLabelScorer()
    store_untrained_net(config)
    samples = episode_samples(config, range(8))
    buffer = Buffer(str(tmp_path / "buf"))
    for f in sorted({s["final"] for s in samples}):
        buffer.add(f, {"fake_target": 3.0, "sa_score": 3.0, "qed": 0.5}, 1, "x")
    netpolicy.attach_outcomes(config, samples, buffer)
    model, meta = netpolicy.train(config, samples)
    store = ModelStore(str(tmp_path / "net"))
    store.save(model, meta)
    netpolicy._loaded.clear()
    scorer = NetLabelScorer()
    assert scorer.head == 1 and scorer.version == 2 and scorer.kind == "batch" and scorer.unit_range == (0.0, 1.0)
    states = [run(config, seed=s)[1] for s in (11, 12)]
    scores = scorer.score_many(states)
    assert len(scores) == 2 and all(0.0 <= v <= 1.0 for v in scores)
    assert scorer.score_many([]) == [] and scorer.score(states[0]) == pytest.approx(scores[0], abs=1e-6)
    assert ScoreCache().score_many(scorer, states) == pytest.approx(scores)
    product = registry.make_scorer("product", registry.ScorerContext(protein="her2"))
    assert product.components[0][0].name == "net_label" and product.kind == "batch"


# ------------------------------------------------------------------------------------------------ the campaign
def campaign(graph_config, tmp_path, bootstrap, rounds=2):
    from campaign.driver import Campaign
    from oracles.qed import QedOracle
    from oracles.sa import SaOracle
    from search.base import setup_process
    from test_policy_fit import NitrogenOracle

    config = single(graph_config, tmp_path, net={"min_samples": 40, "window_rounds": 2, "epoch_fraction": 0.5},
                    campaign={"rounds": rounds, "molecules_per_round": 10, "generation_workers": 2, "bootstrap_molecules": bootstrap,
                              "state_dir": str(tmp_path / "state")})
    setup_process(config)
    return Campaign(config, [NitrogenOracle(), SaOracle(), QedOracle()]).run()


def test_a_campaign_labels_every_episode_and_trains_one_network_from_scratch(graph_config, tmp_path):
    from learning.buffer import Buffer
    from learning.store import ModelStore

    rows = campaign(graph_config, tmp_path, bootstrap=40)
    assert [r["round"] for r in rows] == [0, 1, 2]
    zero, first, second = rows
    assert zero["kind"] == "bootstrap" and zero["labelled"] == zero["selected"] > 20
    assert "net_pretrain_samples" not in zero                                                  # round 0 trains nothing: it is the reference
    store = ModelStore(str(tmp_path / "net"))
    assert store.meta(1)["untrained"] is True                                                 # the campaign stored the untrained network
    assert zero["net_version"] == 2 and store.meta(2)["untrained"] is True                    # ... and, after round 0, one that starts at the reference
    assert len(store.meta(2)["value_start"]) == 4 and zero["net_value_start"] == store.meta(2)["value_start"]
    assert first["net_used"] == 2 and first["net_version"] == 3 and second["net_used"] == 3 and second["net_version"] == 4
    assert first["labelled"] == first["selected"] <= 10 and first["selected"] >= 1          # the final molecules of the episodes, nothing else
    assert first["net_outcomes_labelled"] >= 1 and first["net_exposure"] > 0 and first["net_outcome_exposure"] > 0
    assert "version_trained" not in first                                                      # no surrogate was trained
    assert not os.path.exists(tmp_path / "models") or ModelStore(str(tmp_path / "models")).latest() is None
    meta = store.meta(4)
    assert meta["outcome"] == "oracle" and meta["heads"] == ["product", "0:net_label", "1:sa_score", "2:qed"] and not meta.get("untrained")
    assert sorted(os.listdir(tmp_path / "net" / "samples")) == ["r0001.joblib", "r0002.joblib"]
    assert all(r["source"].startswith(("round0", "round1", "round2")) for r in Buffer(str(tmp_path / "buf")).rows())
    assert "net outcomes labelled" in (tmp_path / "state" / "report.md").read_text()


def test_the_untrained_values_can_start_at_the_reference_level(graph_config, tmp_path):
    from learning import netpolicy

    config = single(graph_config, tmp_path)
    plain = netpolicy.initial_model(config)
    start = netpolicy.initial_model(config, [0.1, 0.2, np.nan, 0.6])
    heads = netpolicy.head_names(config)
    assert len(heads) == 4 and not start.trained
    bias = start.state["value.2.bias"].numpy()
    assert 1 / (1 + np.exp(-bias)) == pytest.approx([0.1, 0.2, 0.5, 0.6], abs=1e-4)
    assert plain.state["value.2.bias"].abs().sum() == 0                                         # without a level every head says 0.5


def test_a_campaign_can_skip_round_zero(graph_config, tmp_path):
    rows = campaign(graph_config, tmp_path, bootstrap=0, rounds=1)
    assert [r["round"] for r in rows] == [1] and rows[0]["net_used"] == 1 and rows[0]["net_version"] == 2


def test_the_report_has_a_diversity_section(graph_config, tmp_path):
    rows = campaign(graph_config, tmp_path, bootstrap=40, rounds=1)
    zero, first = rows
    assert 0.0 < zero["div_internal"] < 1.0 and zero["div_novelty"] is None and "div_distinct" not in zero
    assert 0.0 < first["div_internal"] < 1.0 and 0.0 <= first["div_novelty"] <= 1.0 and 0.0 < first["div_distinct"] <= 1.0
    assert 0.0 < first["div_scaffolds"] <= 1.0 and 0.0 < first["div_top_scaffold_share"] <= 1.0 and first["div_top_internal"] is not None
    assert "diversity (top 20%)" in (tmp_path / "state" / "report.md").read_text()


def test_set_diversity():
    from learning.diversity import set_diversity

    same = set_diversity(["CCO", "CCO", "CCO", "CCO"])
    assert same["internal"] == pytest.approx(0.0) and same["nn"] == pytest.approx(1.0) and same["top_scaffold_share"] == 1.0
    mixed = set_diversity(["CCO", "c1ccccc1O", "C1CCNCC1", "CC(=O)Nc1ccc(F)cc1"], reference=["CCO"])
    assert mixed["internal"] > 0.7 and mixed["scaffolds"] > 0.5 and 0.0 <= mixed["novelty"] <= 1.0
    assert set_diversity(["CCO", "CCN"]) == {}
