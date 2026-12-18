"""PUCT (search.puct) and its policy/value network (learning.netpolicy): the engine, the samples it records, the network, training,
the stored model used by a later search, the configuration."""

import os
import random

import pytest

from scoring import registry
from scoring.cache import ScoreCache
from search.base import make_search, new_state, setup_process
from settings.config import Config

from test_graph_integration import graph_config, graph_dir, REFERENCE  # noqa: F401  (fixtures)

pytestmark = pytest.mark.skipif(not os.path.isfile(REFERENCE), reason="data/drugs/standardized.csv missing")
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

COMPONENTS = [{"scorer": "sa_score", "worst": 6, "best": 1}, {"scorer": "qed", "worst": 0.1, "best": 0.8}]


def puct_config(graph_config, tmp_path, net=None, puct=None, **kw):
    puct = {"scorer": "product", "simulations": 24, "batch": 4, "rollout": "prior", **(puct or {})}
    net = {"use": False, **(net or {})}
    if net["use"]:
        net = {"hidden_channels": 16, "num_layers": 2, "head_hidden": 16, "hash_buckets": 256, "move_dim": 8, "epochs": 3, "min_samples": 8,
               "batch_size": 16, "validation_fraction": 0.4, **net}
    paths = {"net_dir": str(tmp_path / "net"), **kw.pop("paths", {})}
    return graph_config(algorithm="puct", puct=puct, net=net, product={"components": COMPONENTS}, harvest=8, paths=paths, **kw)


def run(config, seed=1):
    setup_process(config)
    random.seed(seed)
    search = make_search(config, registry.ScorerContext(protein="her2"), "", ScoreCache())
    return search, search.run(new_state())


# ------------------------------------------------------------------------------------------------ the engine
def test_a_search_spends_its_budget_and_returns_a_molecule(graph_config, tmp_path):
    search, state = run(puct_config(graph_config, tmp_path))
    assert state.terminal() and state.is_complete()
    assert search.stats["simulations"] == 24
    assert 0 < len(search.harvest_list()) <= 8
    utilities = [u for _, u in search.harvest_list()]
    assert utilities == sorted(utilities, reverse=True) and all(0.0 <= u <= 1.0 for u in utilities)
    assert search.best[0] == pytest.approx(utilities[0])
    assert set(search.harvest_sequences()) == {s for s, _ in search.harvest_list()}


def test_one_simulation_is_a_plain_prior_playout(graph_config, tmp_path):
    search, state = run(puct_config(graph_config, tmp_path, puct={"simulations": 1}))
    assert search.stats["simulations"] == 1 and search.stats["rollouts"] == 1 and state.terminal()


def test_the_search_is_reproducible_and_batch_size_does_not_change_the_budget(graph_config, tmp_path):
    a, sa = run(puct_config(graph_config, tmp_path), seed=5)
    b, sb = run(puct_config(graph_config, tmp_path), seed=5)
    assert sa.to_smiles() == sb.to_smiles() and a.harvest_list() == b.harvest_list()
    c, _ = run(puct_config(graph_config, tmp_path, puct={"batch": 1}), seed=5)
    assert c.stats["simulations"] == 24 and c.stats["collisions"] == 0


def test_virtual_loss_spreads_a_batch_over_the_tree(graph_config, tmp_path):
    search, _ = run(puct_config(graph_config, tmp_path, puct={"simulations": 64, "batch": 16, "virtual_loss": 3}))
    assert search.stats["simulations"] == 64 and search.stats["expansions"] > 8


def test_a_failed_score_is_never_selected(graph_config, tmp_path, monkeypatch):
    from scoring.product import ProductScorer
    real = ProductScorer.factors_many

    def broken(self, states):
        out = real(self, states)
        out[::2, 0] = float("nan")                           # every other molecule: a component failed
        return out

    monkeypatch.setattr(ProductScorer, "factors_many", broken)
    search, state = run(puct_config(graph_config, tmp_path))
    assert search.stats["failures"] > 0 and state.terminal()
    assert all(u >= 0 for _, u in search.harvest_list())


def test_a_checkpointed_tree_pickles(graph_config, tmp_path):
    import pickle
    config = puct_config(graph_config, tmp_path, puct={"simulations": 12})
    setup_process(config)
    s = make_search(config, registry.ScorerContext(protein="her2"), "", ScoreCache())
    s.start = new_state()
    from search.puct import Node, Tree
    tree = Tree(Node(s.start.clone()))
    s._root = tree.root
    s._step(tree)
    back = pickle.loads(pickle.dumps(tree))
    assert back.simulations == tree.simulations and back.root.n == tree.root.n and len(back.root.children) == len(tree.root.children)


# ------------------------------------------------------------------------------------------------ the network
def test_features_of_the_empty_state_and_a_one_atom_state(graph_config, tmp_path):
    from learning.netpolicy import featurize
    setup_process(puct_config(graph_config, tmp_path))
    state = new_state()
    x, edges, attrs, glob = featurize(state)
    assert x.shape[0] == 1 and edges.shape == (2, 0) and glob.shape == (5,)
    state.play(state.legal_moves()[0])
    x, edges, attrs, glob = featurize(state)
    assert x.shape[0] == 1 and edges.shape == (2, 0)


def test_an_untrained_network_changes_nothing(graph_config, tmp_path):
    from learning.netpolicy import PolicyValueModel, architecture, head_names, move_ids
    import numpy as np
    config = puct_config(graph_config, tmp_path, net={"use": True})
    setup_process(config)
    model = PolicyValueModel(architecture(config), head_names(config))
    model.state = {k: v.cpu() for k, v in model.build().state_dict().items()}
    state = new_state()
    for _ in range(4):
        state.play(state.legal_moves()[0])
    ids = [move_ids(state.policy_codes(state.legal_moves()), 256)]
    corrections, values = model.infer([state], ids)
    assert np.allclose(corrections[0], 0.0) and values.shape == (1, 1) and 0.0 < values[0, 0] < 1.0


def test_samples_are_recorded_trained_on_and_used_by_the_next_search(graph_config, tmp_path):
    from learning import netpolicy
    from learning.store import ModelStore
    config = puct_config(graph_config, tmp_path, net={"use": True}, puct={"simulations": 60, "batch": 8, "record_nodes": 16})
    samples = []
    for seed in range(8):
        search, _ = run(config, seed=seed)                  # no stored network yet: rollouts fall back to the prior
        assert search.net is None and search.rollout == "prior"
        samples += search.samples
    assert samples and all(len(s["target"]) == len(s["beta"]) and abs(s["target"].sum() - 1) < 1e-4 for s in samples)
    netpolicy.save_samples(str(tmp_path / "net"), 1, samples)
    loaded = netpolicy.load_samples(str(tmp_path / "net"))
    assert len(loaded) == len(samples)
    model, meta = netpolicy.train(config, loaded)
    assert model is not None, meta
    assert meta["val_policy_ce"] >= 0 and "val_prior_ce" in meta
    ModelStore(str(tmp_path / "net")).save(model, meta)
    netpolicy._loaded.clear()
    for rollout in ("net", "prior", "none"):
        cfg = puct_config(graph_config, tmp_path, net={"use": True}, puct={"simulations": 20, "rollout": rollout})
        search, state = run(cfg)
        assert search.net is not None and search.net_version == 1 and search.rollout == rollout
        assert state.terminal() and search.stats["simulations"] == 20 and search.stats["net_calls"] > 0
    # a second network with a head per product component trains on the same samples
    cfg = puct_config(graph_config, tmp_path, net={"use": True, "heads": "per_target"})
    model, meta = netpolicy.train(cfg, loaded)
    assert model is not None and model.head_names == ["product", "0:sa_score", "1:qed"]


def test_too_few_samples_are_not_trained_on(graph_config, tmp_path):
    from learning import netpolicy
    config = puct_config(graph_config, tmp_path, net={"use": True, "min_samples": 100})
    model, meta = netpolicy.train(config, [])
    assert model is None and "reason" in meta


# ------------------------------------------------------------------------------------------------ configuration
def test_configuration_rules(graph_config, tmp_path):
    base = dict(generator="graph", algorithm="puct", product={"components": COMPONENTS})
    Config(**base, puct={"scorer": "product"})
    with pytest.raises(ValueError):
        Config(**base, puct={"scorer": "product", "simulations": 0})
    with pytest.raises(ValueError):
        Config(**base, puct={"scorer": "product", "rollout": "none"})                    # none needs the network
    with pytest.raises(ValueError):
        Config(**base, puct={"scorer": "lipinski"}, net={"use": True})                   # value heads need a product in [0, 1]
    with pytest.raises(ValueError):
        Config(algorithm="puct", puct={"scorer": "product"}, product={"components": COMPONENTS}, net={"use": True})   # token generator
    with pytest.raises(ValueError):
        Config(algorithm="nmcs", net={"use": True}, generator="graph")
    with pytest.raises(ValueError):
        Config(**base, puct={"scorer": "product"}, net={"heads": "many"})
    one = Config(**base, puct={"scorer": "product"})
    two = Config(**base, puct={"scorer": "product", "c_puct": 2.0})
    assert one.fingerprint() != two.fingerprint() and "PUCT" in one.describe()


# ------------------------------------------------------------------------------------------------ the campaign
def test_a_campaign_records_samples_trains_the_network_and_searches_with_it(graph_config, tmp_path):
    import json
    from campaign.driver import Campaign
    from learning.store import ModelStore
    from oracles.sa import SaOracle
    from test_policy_fit import NitrogenOracle

    config = puct_config(graph_config, tmp_path, net={"use": True, "heads": "per_target"},
                         puct={"simulations": 40, "batch": 8, "record_nodes": 16},
                         seed=1, surrogate={"target": "fake_target", "maximize": True},
                         campaign={"rounds": 2, "molecules_per_round": 6, "generation_workers": 2,
                                   "state_dir": str(tmp_path / "state")},
                         paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models")})
    setup_process(config)
    rows = Campaign(config, [NitrogenOracle(), SaOracle()]).run()
    assert [r["round"] for r in rows] == [1, 2]                       # no surrogate, no policy: no round 0
    first, second = rows
    assert first["net_used"] is None and first["net_samples_recorded"] > 0 and first["net_version"] == 1, first
    assert second["net_used"] == 1 and second["net_version"] == 2 and second["net_samples_recorded"] > 0
    assert ModelStore(str(tmp_path / "net")).latest() == 2
    assert ModelStore(str(tmp_path / "net")).meta(2)["heads"] == ["product", "0:sa_score", "1:qed"]
    assert sorted(os.listdir(tmp_path / "net" / "samples")) == ["r0001.joblib", "r0002.joblib"]
    assert "net fitted" in (tmp_path / "state" / "report.md").read_text()
    assert json.load(open(tmp_path / "state" / "round_001" / "candidates.json"))


# ------------------------------------------------------------------------------------------------ AlphaZero self-play
def episode_config(graph_config, tmp_path, net=False, **puct):
    puct = {"play": "episode", "rollout": "none", "simulations": 8, "batch": 4, "record_nodes": 40, "root_noise": 0.25, **puct}
    return puct_config(graph_config, tmp_path, net={"use": net, "value_target": "outcome"} if net else None, puct=puct)


def test_an_episode_builds_one_molecule_move_by_move_without_a_stored_network(graph_config, tmp_path):
    search, state = run(episode_config(graph_config, tmp_path, net=True))
    assert search.net is None
    assert state.terminal() and state.is_complete()
    assert search.stats["decisions"] > 3 and search.stats["episode_moves"] >= search.stats["decisions"]
    assert search.stats["simulations"] == 8 * search.stats["decisions"]           # `simulations` PER POSITION with a choice
    assert search.stats["rollouts"] == 0 and search.best is not None
    again, other = run(episode_config(graph_config, tmp_path, net=True))
    assert other.to_smiles() == state.to_smiles()                                  # seeded
    _, different = run(episode_config(graph_config, tmp_path, net=True), seed=2)
    assert different.to_smiles() != state.to_smiles()


def test_the_temperature_draws_moves_from_the_visit_counts(graph_config, tmp_path):
    import numpy as np
    config = episode_config(graph_config, tmp_path, net=True, temperature=1.0, temperature_moves=2, temperature_late=0.0)
    setup_process(config)
    search = make_search(config,
                         registry.ScorerContext(protein="her2"), "", ScoreCache())
    visits = np.array([1.0, 6.0, 3.0])
    random.seed(0)
    late = {search._draw(visits, 5) for _ in range(50)}
    assert late == {1}                                                             # T = 0: always the most visited
    early = [search._draw(visits, 0) for _ in range(3000)]
    shares = np.bincount(early, minlength=3) / 3000.0
    assert shares == pytest.approx([0.1, 0.6, 0.3], abs=0.04)                      # T = 1: proportional to the visits


def test_episode_samples_carry_the_outcome_and_the_network_is_used_without_rollouts(graph_config, tmp_path):
    from learning import netpolicy
    from learning.store import ModelStore
    import numpy as np
    config = episode_config(graph_config, tmp_path, net=True)
    samples = []
    for seed in range(12):
        search, _ = run(config, seed=seed)
        assert search.net is None and search.rollout == "none"                      # first round: no network yet, constant leaf value
        by_search = [s for s in search.samples]
        assert by_search and all(np.allclose(s["v_out"], by_search[0]["v_out"]) for s in by_search)    # one outcome per episode
        assert all(abs(s["target"].sum() - 1) < 1e-4 and len(s["target"]) >= 2 for s in by_search)
        samples += by_search
    model, meta = netpolicy.train(config, samples)
    assert model is not None, meta
    ModelStore(str(tmp_path / "net")).save(model, meta)
    netpolicy._loaded.clear()
    search, state = run(config, seed=9)
    assert search.net is not None and search.stats["net_calls"] > search.stats["decisions"] and state.terminal()
    assert search.stats["rollouts"] == 0


def test_episode_configuration(graph_config, tmp_path):
    base = dict(generator="graph", algorithm="puct", product={"components": COMPONENTS})
    Config(**base, puct={"scorer": "product", "play": "episode", "rollout": "none"}, net={"use": True, "value_target": "outcome"})
    with pytest.raises(ValueError):
        Config(**base, puct={"scorer": "product", "play": "game"})
    with pytest.raises(ValueError):
        Config(**base, puct={"scorer": "product", "temperature": -1.0})
    with pytest.raises(ValueError):
        Config(**base, puct={"scorer": "product"}, net={"value_target": "final"})
    assert "episode" in Config(**base, puct={"scorer": "product", "play": "episode"}).describe()


# ------------------------------------------------------------------------------------------------ round-0 pre-training
def test_round_zero_pretrains_the_network_from_the_labelled_playouts(graph_config, tmp_path):
    from campaign.driver import Campaign
    from learning import netpolicy
    from learning.buffer import Buffer
    from learning.store import ModelStore
    from oracles.sa import SaOracle
    from test_policy_fit import NitrogenOracle

    config = graph_config(algorithm="puct", harvest=6, seed=1, surrogate={"kind": "rf", "target": "fake_target", "maximize": True, "min_train": 20},
                          puct={"scorer": "product", "play": "episode", "rollout": "none", "simulations": 6, "batch": 3},
                          product={"components": [{"scorer": "surrogate", "worst": 0, "best": 10}, {"scorer": "qed"}], "floor": 0.05},
                          net={"use": True, "heads": "per_target", "value_target": "outcome", "hidden_channels": 16, "num_layers": 2,
                               "head_hidden": 16, "hash_buckets": 256, "move_dim": 8, "epochs": 3, "min_samples": 40, "batch_size": 32,
                               "validation_fraction": 0.3, "pretrain_nodes": 6},
                          campaign={"rounds": 1, "molecules_per_round": 4, "generation_workers": 2, "bootstrap_molecules": 60,
                                    "state_dir": str(tmp_path / "state")},
                          paths={"net_dir": str(tmp_path / "net"), "buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models")})
    setup_process(config)
    rows = Campaign(config, [NitrogenOracle(), SaOracle()]).run()
    first, second = rows
    assert first["kind"] == "bootstrap" and first["net_pretrain_samples"] > 100 and first["net_version"] == 1, first
    assert second["net_used"] == 1 and second["net_version"] == 2                      # round 1 searched with the pre-trained network
    meta = ModelStore(str(tmp_path / "net")).meta(1)
    assert meta["heads"] == ["product", "0:surrogate", "1:qed"] and meta["val_policy_ce"] >= 0
    recorded = [r for r in Buffer(str(tmp_path / "buf")).rows() if r["source"].startswith("round0:") and r["meta"].get("sequence")]
    assert len(recorded) >= 50                                                         # the playouts' moves travel into the buffer rows
    # the pre-trained network starts as the prior: the policy correction is (almost) zero
    model = netpolicy.load_net(config)[0]
    state = new_state()
    ids = [netpolicy.move_ids(state.policy_codes(state.legal_moves()), 256)]
    corrections, values = model.infer([state], ids)
    assert abs(corrections[0]).max() < 1.0 and 0.0 <= values[0, 0] <= 1.0


def test_pretraining_can_be_switched_off(graph_config, tmp_path):
    from settings.config import Config
    assert Config(generator="graph", algorithm="puct", puct={"scorer": "product"}, product={"components": COMPONENTS},
                  net={"use": True, "pretrain": False}).net.pretrain is False
    with pytest.raises(ValueError):
        Config(generator="graph", algorithm="puct", puct={"scorer": "product"}, product={"components": COMPONENTS},
               net={"use": True, "pretrain_nodes": 0})
