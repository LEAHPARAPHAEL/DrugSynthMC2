"""algorithm: sample (batch sampling from the persistent policy, no search): config, log-probabilities, the campaign round."""

import json
import math
import os
import random

import pytest

from campaign.driver import Campaign
from learning.buffer import Buffer
from oracles.sa import SaOracle
from search.base import make_search, new_state, setup_process
from search.policy import Policy, sample_playout, sequence_logprobs, softmax
from settings.config import Config, SampleConfig

from test_graph_integration import REFERENCE, graph_config, graph_dir  # noqa: F401  (fixtures)
from test_policy_fit import NitrogenOracle

needs_reference = pytest.mark.skipif(not os.path.isfile(REFERENCE), reason="data/drugs/standardized.csv missing")


def test_the_sample_section_is_validated_and_the_effort_keys_are_not_in_the_fingerprint():
    for bad in ({"scorer": "nope"}, {"playouts": 0}, {"shortlist": 10, "playouts": 5}, {"pool_random": -1}, {"epsilon": 1.0}):
        with pytest.raises(ValueError):
            SampleConfig(**bad)
    a = Config(algorithm="sample", sample={"playouts": 1000, "chunk": 100, "shortlist": 10})
    b = Config(algorithm="sample", sample={"playouts": 5000, "chunk": 500, "shortlist": 10})
    c = Config(algorithm="sample", sample={"playouts": 1000, "chunk": 100, "shortlist": 11})
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()
    assert a.named_scorers() == {"lipinski"} and "sample" in a.describe()
    with pytest.raises(ValueError, match="no search"):
        make_search(a, None, "", None)
    with pytest.raises(ValueError):                         # NMCS-only keys do not apply
        Config(algorithm="sample", width=3)


@needs_reference
def test_log_probabilities_of_a_played_sequence(graph_config):
    config = graph_config()
    setup_process(config)
    state = new_state()
    steps, _ = sample_playout(state, Policy(), SampleConfig(epsilon=0.0), config.heuristic_weight, random.Random(3))
    logp, logp0 = sequence_logprobs(steps, Policy(), 0.0)
    expected = sum(math.log(softmax(beta)[chosen]) for codes, beta, chosen in steps if len(codes) > 1)
    assert logp == pytest.approx(expected) == pytest.approx(logp0) and logp < 0
    # a policy that raises the chosen moves makes the sequence likelier than under the prior
    policy = Policy()
    for codes, beta, chosen in steps:
        if len(codes) > 1:
            policy.w[2][codes[chosen][2]] = 1.0
    boosted, prior = sequence_logprobs(steps, policy, 0.0)
    assert prior == pytest.approx(logp0) and boosted > prior
    floored, _ = sequence_logprobs(steps, policy, 0.5)
    assert prior < floored < boosted or floored == pytest.approx(boosted, abs=1.0)


@needs_reference
def test_a_sampling_campaign_labels_the_shortlist_and_a_random_part_of_the_pool(graph_config, tmp_path):
    config = graph_config(algorithm="sample", seed=1, sample={"scorer": "lipinski", "playouts": 120, "chunk": 40, "shortlist": 30,
                                                              "pool_random": 10},
                          surrogate={"target": "fake_target", "maximize": True},
                          policy={"use": True, "min_molecules": 60, "kl_budget": 0.1},
                          paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models"),
                                 "policy_dir": str(tmp_path / "policy")},
                          campaign={"rounds": 2, "molecules_per_round": 3, "generation_workers": 2, "bootstrap_molecules": 150,
                                    "label_per_round": {"top": 6, "uncertain": 0, "random": 4}, "state_dir": str(tmp_path / "state")})
    setup_process(config)
    rows = Campaign(config, [NitrogenOracle(), SaOracle()]).run()
    assert [r["kind"] for r in rows] == ["bootstrap", "search", "search"]
    first = rows[1]
    assert first["playouts"] > 60 and first["distinct"] <= first["playouts"] and first["results"] <= 30 and 0 < first["pool_random"] <= 10
    assert first["shortlist_reward_mean"] >= first["pool_reward_mean"] and first["policy_used"] == 1 and rows[2]["policy_used"] == 2
    assert first["selected"] <= 10 and 0 < first["div_distinct"] <= 1.0 and "sampling entropy" in (tmp_path / "state" / "report.md").read_text()
    folder = tmp_path / "state" / "round_001"
    candidates, selected = json.load(open(folder / "candidates.json")), json.load(open(folder / "selected.json"))
    assert {i["slice"] for i in selected.values()} == {"top", "random"}
    tops = [s for s, i in selected.items() if i["slice"] == "top"]
    assert tops == candidates[:len(tops)]                                # the best of the shortlist, in reward order
    assert all(s in candidates[first["results"]:] for s, i in selected.items() if i["slice"] == "random")
    behaviour = json.load(open(folder / "behaviour.json"))
    assert set(behaviour) == set(candidates) and all(len(v) == 2 and v[0] <= 0 and v[1] <= 0 for v in behaviour.values())
    row = Buffer(str(tmp_path / "buf")).row(tops[0])
    assert row["meta"]["logp"] == pytest.approx(behaviour[tops[0]][0]) and row["meta"]["logp0"] <= 0 and row["meta"]["sequence"]


# ------------------------------------------------------------------------------------------------ the soft-target fit
def test_soft_weights():
    import numpy as np
    from learning.policy_fit import effective_sample_size, soft_weights

    adv = np.array([-1.0, 0.0, 1.0, 2.0])
    w = soft_weights(adv, np.zeros(4), 1.0, 5.0)
    assert w.mean() == pytest.approx(1.0) and list(w) == sorted(w) and w[3] / w[2] == pytest.approx(math.e)    # exp(adv / tau), best counts most
    assert soft_weights(adv, np.zeros(4), 100.0, 5.0).std() < 0.05                                           # a high temperature: nearly uniform
    assert effective_sample_size(np.ones(10)) == pytest.approx(10.0) and effective_sample_size(w) < 4
    ratio = soft_weights(np.zeros(3), np.array([0.0, 2.0, 50.0]), 1.0, 3.0)                                  # sampled less likely than under the prior: up
    assert ratio[1] / ratio[0] == pytest.approx(math.exp(2.0)) and ratio[2] / ratio[0] == pytest.approx(math.exp(3.0))   # ... clipped at 3
    assert soft_weights(adv, np.zeros(4), 1.0, 5.0, np.array([1.0, 1.0, 1.0, 3.0]))[3] > w[3]               # an audited molecule counts more


def test_policy_config_has_the_soft_fit_keys():
    from settings.config import PolicyConfig
    assert PolicyConfig().fit == "advantage"
    for bad in ({"fit": "nope"}, {"tau": 0.0}, {"max_log_ratio": -1.0}):
        with pytest.raises(ValueError):
            PolicyConfig(**bad)


@needs_reference
def test_the_soft_fit_moves_the_playouts_towards_what_the_oracle_rewards(graph_config, tmp_path):
    import numpy as np
    from learning.policy_fit import fit_policy
    from test_policy_fit import labelled_buffer, nitrogen_fraction, playouts, policy_config

    config = policy_config(graph_config, fit="soft", tau=1.0, kl_budget=0.3)
    setup_process(config)
    buffer = labelled_buffer(tmp_path / "buf", playouts(500, seed=1))
    policy, meta = fit_policy(config, buffer, str(tmp_path / "policy"))
    assert policy is not None, meta
    assert meta["fit"] == "soft" and meta["holdout_gain"] > 0 and meta["kl"] <= 0.3 * 1.15
    assert 1.0 < meta["ess"] <= meta["molecules_used"] and meta["with_logp"] == 0 and meta["ratio_clipped"] == 0.0
    fresh = [nitrogen_fraction(s) for s, _ in playouts(250, policy, seed=7)]
    prior = [nitrogen_fraction(s) for s, _ in playouts(250, None, seed=7)]
    assert np.mean(fresh) > np.mean(prior) + 0.01
    # a smaller temperature is a sharper target: lower effective sample size, larger fit
    sharp, sharp_meta = fit_policy(policy_config(graph_config, fit="soft", tau=0.3, kl_budget=3.0), buffer, str(tmp_path / "policy2"))
    assert sharp_meta["ess"] < meta["ess"]
