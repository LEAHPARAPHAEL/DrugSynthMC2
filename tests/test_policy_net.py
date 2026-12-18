"""policy.model: network (2026-12-14): playouts in lockstep with one network call per move step, the network fit, a campaign round."""

import os
import random

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from campaign.driver import Campaign
from learning.netpolicy import PolicyValueModel
from learning.policy_net import corrector, fit_policy_network
from learning.store import ModelStore
from oracles.sa import SaOracle
from search.base import setup_process
from search.lockstep import lockstep_playouts
from settings.config import Config
from utils.smiles_utils import get_valid_smiles

from test_graph_integration import REFERENCE, graph_config, graph_dir  # noqa: F401  (fixtures)
from test_policy_fit import NitrogenOracle, labelled_buffer, nitrogen_fraction, playouts

needs_reference = pytest.mark.skipif(not os.path.isfile(REFERENCE), reason="data/drugs/standardized.csv missing")
SMALL_NET = {"hidden_channels": 24, "num_layers": 2, "num_timesteps": 1, "move_dim": 8, "head_hidden": 24, "hash_buckets": 512,
             "epochs": 6, "patience": 3, "batch_size": 64, "device": "cpu", "predict_device": "cpu", "warm_start": False}


def network_config(graph_config, tmp_path, **policy):
    return graph_config(algorithm="sample", surrogate={"target": "fake_target", "maximize": True}, net=SMALL_NET,
                        policy={"use": True, "model": "network", "min_molecules": 60, "kl_budget": 0.3, "nodes": 6, **policy},
                        paths={"policy_dir": str(tmp_path / "policy")})


def test_the_network_model_has_its_own_rules():
    ok = {"use": True, "model": "network"}
    Config(algorithm="sample", generator="graph", policy=ok)
    for config in ({"algorithm": "gnrpa", "policy": ok}, {"algorithm": "sample", "policy": {"model": "network"}},
                   {"algorithm": "sample", "policy": dict(ok, fit="soft")}):
        with pytest.raises(ValueError):
            Config(generator="graph", **config)
    with pytest.raises(ValueError):
        Config(algorithm="sample", generator="graph", policy={"use": True, "model": "forest"})
    tables = Config(algorithm="sample", generator="graph", policy={"use": True})
    assert tables.fingerprint() != Config(algorithm="sample", generator="graph", policy=ok).fingerprint()
    assert "network" in Config(algorithm="sample", generator="graph", policy=ok).describe()


@needs_reference
def test_lockstep_playouts_make_one_call_per_move_step_for_all_playouts(graph_config):
    config = graph_config()
    setup_process(config)
    calls = []

    def zero(states, codes):
        calls.append(len(states))
        assert all(len(c) > 1 for c in codes)                       # forced moves never reach the policy
        return [np.zeros(len(c)) for c in codes]

    done = lockstep_playouts(30, zero, 1.0, 0.05, random.Random(1))
    assert len(done) == 30 and all(p.state.terminal() and get_valid_smiles(p.state) for p in done)
    assert max(calls) > 10 and len(calls) < 120                    # 30 playouts, not 30 x the moves of a playout
    # a zero correction is the prior: the two log-probabilities agree
    assert all(p.logp == pytest.approx(p.logp0) and p.logp < 0 for p in done)
    again = lockstep_playouts(30, zero, 1.0, 0.05, random.Random(1))
    assert [p.state.to_smiles() for p in again] == [p.state.to_smiles() for p in done]


@needs_reference
def test_lockstep_follows_the_correction(graph_config):
    setup_process(graph_config())

    def favour_nitrogen(states, codes):
        return [np.array([2.0 if m.kind == "atom" and m.a == "N" else 0.0 for m in s.legal_moves()]) for s in states]

    boosted = lockstep_playouts(120, favour_nitrogen, 1.0, 0.0, random.Random(5))
    plain = lockstep_playouts(120, lambda s, c: [np.zeros(len(x)) for x in c], 1.0, 0.0, random.Random(5))
    share = lambda plays: np.mean([nitrogen_fraction(get_valid_smiles(p.state)) for p in plays])
    assert share(boosted) > share(plain) + 0.01
    assert np.mean([p.logp - p.logp0 for p in boosted]) > 0           # the boosted policy finds its own moves likelier than the prior does


@needs_reference
def test_the_network_fit_raises_what_the_oracle_rewards_and_keeps_its_budget(graph_config, tmp_path):
    config = network_config(graph_config, tmp_path)
    setup_process(config)
    buffer = labelled_buffer(tmp_path / "buf", playouts(500, seed=1))
    model, meta = fit_policy_network(config, buffer, str(tmp_path / "policy"))
    assert isinstance(model, PolicyValueModel), meta
    assert meta["holdout_gain"] > 0 and meta["kl"] == pytest.approx(0.3, rel=0.2) and 0 < meta["scale"] <= 1.5
    assert meta["samples"] <= 6 * meta["molecules_used"] and meta["model"] == "network"
    model.set_runtime(config.net)
    fresh = lockstep_playouts(200, corrector(model), 1.0, 0.0, random.Random(7))
    prior = lockstep_playouts(200, lambda s, c: [np.zeros(len(x)) for x in c], 1.0, 0.0, random.Random(7))
    share = lambda plays: np.mean([nitrogen_fraction(get_valid_smiles(p.state)) for p in plays])
    assert share(fresh) > share(prior) + 0.01
    # the replays are cached in shards: a second fit replays nothing
    shards = lambda: sorted(os.listdir(os.path.join(tmp_path / "policy", "net_replays", os.listdir(tmp_path / "policy" / "net_replays")[0])))
    before = shards()
    fit_policy_network(config, buffer, str(tmp_path / "policy"))
    assert shards() == before


@needs_reference
def test_no_network_without_signal_or_data(graph_config, tmp_path):
    config = network_config(graph_config, tmp_path)
    setup_process(config)
    few = labelled_buffer(tmp_path / "few", playouts(20, seed=2))
    model, meta = fit_policy_network(config, few, str(tmp_path / "policy"))
    assert model is None and "min_molecules" in meta["reason"]
    flat = labelled_buffer(tmp_path / "flat", playouts(120, seed=3), reward=lambda s: 1.0)
    model, meta = fit_policy_network(config, flat, str(tmp_path / "policy"))
    assert model is None and "same" in meta["reason"]


@needs_reference
def test_a_campaign_with_a_policy_network_samples_with_the_previous_version(graph_config, tmp_path):
    config = graph_config(algorithm="sample", seed=1, sample={"scorer": "lipinski", "playouts": 90, "chunk": 45, "shortlist": 30, "pool_random": 10},
                          surrogate={"target": "fake_target", "maximize": True}, net=SMALL_NET,
                          policy={"use": True, "model": "network", "min_molecules": 60, "kl_budget": 0.2, "nodes": 6},
                          paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models"), "policy_dir": str(tmp_path / "policy")},
                          campaign={"rounds": 2, "molecules_per_round": 3, "generation_workers": 2, "bootstrap_molecules": 400,
                                    "label_per_round": {"top": 6, "uncertain": 0, "random": 4}, "state_dir": str(tmp_path / "state")})
    setup_process(config)
    rows = Campaign(config, [NitrogenOracle(), SaOracle()]).run()
    assert [r["kind"] for r in rows] == ["bootstrap", "search", "search"]
    assert rows[0].get("policy_skipped") is None, rows[0]["policy_skipped"]
    assert rows[1]["policy_used"] == 1 and rows[2]["policy_used"] == 2 and rows[2]["playouts"] > 40
    stored = ModelStore(str(tmp_path / "policy"))
    assert isinstance(stored.load(stored.latest()), PolicyValueModel)


@needs_reference
def test_the_window_keeps_the_newest_rounds_and_a_warm_start_keeps_the_checkpoint(graph_config, tmp_path):
    from learning.buffer import Buffer
    from learning.policy_fit import labelled_rows
    from settings.config import PolicyConfig

    with pytest.raises(ValueError):
        PolicyConfig(window_rounds=-1)
    config = network_config(graph_config, tmp_path, window_rounds=2)
    setup_process(config)
    buffer = Buffer(str(tmp_path / "buf"))
    molecules = playouts(450, seed=4)
    for i, (smiles, moves) in enumerate(molecules):
        buffer.add(smiles, {"fake_target": nitrogen_fraction(smiles)}, round=i // 150, source="round0:x" if i < 150 else "round1:top", meta={"sequence": moves})
    assert len(labelled_rows(config, buffer)[0]) == 300 and {r["round"] for r in labelled_rows(config, buffer)[0]} == {1, 2}
    assert len(labelled_rows(network_config(graph_config, tmp_path), buffer)[0]) == 450          # 0 = the whole buffer
    # warm start: the stored version is the starting point (and a candidate), so a second fit on the same data cannot be worse
    warm = network_config(graph_config, tmp_path, window_rounds=0)
    warm.net.warm_start = True
    first, meta1 = fit_policy_network(warm, buffer, str(tmp_path / "policy"))
    ModelStore(str(tmp_path / "policy")).save(first, meta1)
    second, meta2 = fit_policy_network(warm, buffer, str(tmp_path / "policy"))
    assert second is not None, meta2
    assert meta2["holdout_fit"] >= meta1["holdout_fit"] - 1e-6
