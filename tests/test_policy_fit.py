"""The persistent search policy: recorded move sequences, replays, the advantage-weighted fit, GNRPA warm start, the loop."""

import json
import os
import random

import numpy as np
import pytest
from rdkit import Chem

import learning.policy_fit as policy_fit
from campaign.driver import Campaign
from graphgame.state import GraphState, Move
from learning.buffer import Buffer
from learning.rewards import product_rewards
from learning.policy_fit import Replays, advantages, fit_policy, gain_over_reference, generator_digest, size_baseline
from learning.store import ModelStore
from oracles.sa import SaOracle
from scoring.cache import ScoreCache
from scoring.registry import ScorerContext
from search.base import make_search, new_state, setup_process
from search.policy import Policy, decode_sequence, encode_sequence, sample_playout
from settings.config import Config
from utils.smiles_utils import get_valid_smiles

from test_graph_integration import REFERENCE, graph_config, graph_dir  # noqa: F401  (fixtures)

pytestmark = pytest.mark.skipif(not os.path.isfile(REFERENCE), reason="data/drugs/standardized.csv missing")


def nitrogen_fraction(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "N") / mol.GetNumHeavyAtoms()


class NitrogenOracle:
    """Fake binding oracle: the score is the number of nitrogen atoms (a signal at a given size: the fraction of N)."""
    name = "fake"
    columns = ("fake_target",)

    def __init__(self):
        from collections import defaultdict
        self.seconds = defaultdict(float)

    def label(self, smiles):
        return [{"fake_target": float(sum(1 for a in Chem.MolFromSmiles(s).GetAtoms() if a.GetSymbol() == "N"))} for s in smiles]

    def close(self):
        pass


def playouts(count, policy=None, seed=0, epsilon=0.0):
    """`count` distinct finished molecules from `policy` (prior when None): [(smiles, encoded moves)]."""
    cfg = Config().gnrpa
    cfg = type(cfg)(epsilon=epsilon)
    rng, found = random.Random(seed), {}
    while len(found) < count:
        state = new_state()
        sample_playout(state, policy or Policy(), cfg, 1.0, rng)
        smiles = get_valid_smiles(state)
        if smiles:
            found.setdefault(smiles, encode_sequence(state.seq))
    return list(found.items())


# ------------------------------------------------------------------------------------------ sequences
def test_a_sequence_survives_json_and_replays_to_the_steps_of_its_playout(graph_config, tmp_path):
    config = graph_config()
    setup_process(config)
    state = new_state()
    steps, _ = sample_playout(state, Policy(), config.gnrpa, 1.0, random.Random(3))
    encoded = json.loads(json.dumps(encode_sequence(state.seq)))
    assert decode_sequence(encoded, Move) == state.seq
    replays = Replays(str(tmp_path), "digest")
    ids, logp, starts, chosen = replays.replay(encoded)
    decisions = [s for s in steps if len(s[0]) > 1]
    assert len(starts) == len(chosen) == len(decisions)
    for k, (codes, beta, pick) in enumerate(decisions):
        lo = starts[k]
        hi = starts[k + 1] if k + 1 < len(starts) else len(logp)
        assert hi - lo == len(codes) and chosen[k] == pick
        assert [tuple(replays.keys[t][i] for t, i in enumerate(row)) for row in ids[lo:hi]] == [tuple(c) for c in codes]
        assert np.allclose(logp[lo:hi], beta, atol=1e-4)                  # heuristic_weight 1: beta = log prior


def test_a_sequence_the_generator_refuses_is_not_a_record(graph_config, tmp_path):
    setup_process(graph_config())
    replays = Replays(str(tmp_path), "d")
    assert replays.replay([["atom", "Xx", 0, 1]]) is None
    state = new_state()
    sample_playout(state, Policy(), Config().gnrpa, 1.0, random.Random(1))
    assert replays.replay(encode_sequence(state.seq)[:-2]) is None          # not a finished molecule


# ----------------------------------------------------------------------------------------- advantages
def test_the_size_baseline_removes_what_size_explains():
    sizes = np.array([10] * 20 + [20] * 20 + [30] * 20)
    rng = np.random.default_rng(0)
    reward = sizes * 2.0 + rng.normal(0, 1, len(sizes))
    base = size_baseline(reward, sizes, 2)
    assert np.allclose(base[sizes == 20], reward[sizes == 20].mean())       # the window holds only the molecules of that size
    adv = advantages(reward, sizes, 2, 3.0)
    assert abs(np.corrcoef(adv, sizes)[0, 1]) < 0.05 and abs(adv.mean()) < 0.05
    assert np.abs(adv).max() <= 3.0
    assert advantages(np.ones(5), np.arange(5) + 8, 2, 3.0) is None         # no spread: nothing to learn
    wide = size_baseline(reward, sizes, 25)                                 # a window wider than the sizes = the global mean
    assert np.allclose(wide, reward.mean())


# ------------------------------------------------------------------------------------------------ fit
def labelled_buffer(directory, molecules, reward=None):
    buffer = Buffer(str(directory))
    for smiles, moves in molecules:
        value = reward(smiles) if reward else nitrogen_fraction(smiles) * Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()
        buffer.add(smiles, {"fake_target": value}, round=0, source="round0:bootstrap", meta={"sequence": moves})
    return buffer


def policy_config(graph_config, **policy):
    return graph_config(algorithm="gnrpa", level=1, harvest=3, surrogate={"target": "fake_target", "maximize": True},
                        policy={"use": True, "min_molecules": 60, "kl_budget": 0.3, **policy},
                        paths={"policy_dir": "policy"})


def test_the_fit_moves_the_playouts_towards_what_the_oracle_rewards_at_equal_size(graph_config, tmp_path):
    config = policy_config(graph_config)
    setup_process(config)
    buffer = labelled_buffer(tmp_path / "buf", playouts(500, seed=1))
    policy, meta = fit_policy(config, buffer, str(tmp_path / "policy"))
    assert policy is not None and meta["holdout_gain"] > 0 and meta["iterations"] >= 1
    assert meta["kl"] == pytest.approx(0.3, rel=0.1) and meta["molecules_used"] == 500 and len(policy) == meta["entries"] > 10
    fresh = [nitrogen_fraction(s) for s, _ in playouts(250, policy, seed=7)]
    prior = [nitrogen_fraction(s) for s, _ in playouts(250, None, seed=7)]
    assert np.mean(fresh) > np.mean(prior) + 0.02                               # more nitrogen per heavy atom than the prior's playouts
    assert (tmp_path / "policy" / "replays.joblib").exists()


def test_audited_molecules_replace_their_label_and_weigh_more_in_the_fit(graph_config, tmp_path):
    audit = {"oracle": "boltz2", "weight": 30.0, "column_range": [0.0, 1.0], "target_range": [0.0, 8.0]}
    config = graph_config(algorithm="gnrpa", level=1, harvest=3, surrogate={"target": "fake_target", "maximize": True},
                          policy={"use": True, "min_molecules": 60, "kl_budget": 0.3}, paths={"policy_dir": "policy"}, audit=audit)
    setup_process(config)
    molecules = playouts(300, seed=5)
    plain_buffer, audited_buffer = labelled_buffer(tmp_path / "plain", molecules), labelled_buffer(tmp_path / "audited", molecules)
    for smiles, _ in molecules[:40]:
        audited_buffer.add(smiles, {"boltz2_prob": (nitrogen_fraction(smiles) * Chem.MolFromSmiles(smiles).GetNumHeavyAtoms() + 1) / 8})
        # the audit oracle sees the same signal, one nitrogen more generous: the label differs, the weight is 30
    plain, plain_meta = fit_policy(config, plain_buffer, str(tmp_path / "p1"))
    weighted, meta = fit_policy(config, audited_buffer, str(tmp_path / "p2"))
    assert plain_meta["audited"] == 0 and meta["audited"] == 40 and meta["molecules_used"] == 300
    assert plain is not None and weighted is not None and plain.w != weighted.w          # the 40 relabelled molecules change the fit


def test_no_policy_without_enough_data_or_any_signal(graph_config, tmp_path):
    config = policy_config(graph_config)
    setup_process(config)
    flat = labelled_buffer(tmp_path / "buf", playouts(100, seed=2), reward=lambda s: 5.0)
    policy, meta = fit_policy(config, flat, str(tmp_path / "policy"))
    assert policy is None and "same" in meta["reason"]                         # every molecule scores the same at its size
    policy, meta = fit_policy(policy_config(graph_config, min_molecules=500), flat, str(tmp_path / "policy"))
    assert policy is None and "labelled molecules" in meta["reason"]


def test_replays_are_cached_and_follow_the_generator_configuration(graph_config, tmp_path, monkeypatch):
    config = policy_config(graph_config)
    setup_process(config)
    buffer = labelled_buffer(tmp_path / "buf", playouts(80, seed=3))
    calls = []
    original = Replays.replay
    monkeypatch.setattr(Replays, "replay", lambda self, encoded: calls.append(1) or original(self, encoded))
    fit_policy(config, buffer, str(tmp_path / "policy"))
    assert len(calls) == 80
    fit_policy(config, buffer, str(tmp_path / "policy"))
    assert len(calls) == 80                                                    # nothing replayed twice
    other = graph_config(graph={"min_count": 4})
    assert generator_digest(other) != generator_digest(config)
    assert Replays(str(tmp_path / "policy"), generator_digest(other)).records == {}


def test_gain_over_the_prior_playouts_of_the_same_size(graph_config, tmp_path):
    setup_process(graph_config())
    prior = playouts(120, seed=4)
    buffer = labelled_buffer(tmp_path / "buf", prior, reward=lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms() * 2.0)
    same = [s for s, _ in prior[:30]]
    assert gain_over_reference(buffer, "fake_target", True, same, 2) == pytest.approx(0.0, abs=2.5)   # the reference's own molecules
    new = "Cc1ccc(NC(=O)c2ccccc2)cc1"
    buffer.add(new, {"fake_target": 100.0}, source="round1:top")
    assert gain_over_reference(buffer, "fake_target", True, [new], 2) > 40
    assert gain_over_reference(buffer, "fake_target", False, [new], 2) < -40                  # lower is better
    assert gain_over_reference(buffer, "fake_target", True, [new], 2, min_reference=500) is None


# ------------------------------------------------------------------------------- GNRPA and the config
def test_gnrpa_starts_from_the_stored_policy_and_records_how_it_built_its_molecules(graph_config, tmp_path):
    config = graph_config(algorithm="gnrpa", level=1, harvest=3, gnrpa={"iterations": 6}, policy={"use": True},
                          paths={"policy_dir": str(tmp_path / "policy")})
    setup_process(config)
    assert make_search(config, ScorerContext(protein="her2", search_depth=16), "", ScoreCache()).policy_version is None      # nothing stored yet
    stored = Policy(({("stop",): 0.5}, {}, {}))
    assert ModelStore(str(tmp_path / "policy")).save(stored, {}) == 1
    search = make_search(config, ScorerContext(protein="her2", search_depth=16), "", ScoreCache())
    assert search.policy_version == 1 and search.base_policy.w[0] == {("stop",): 0.5}
    result = search.run(new_state())
    sequences = search.harvest_sequences()
    assert set(sequences) == {s for s, _ in search.harvest_list()} and 0 < len(sequences) <= 3
    for smiles, moves in sequences.items():                                    # the recorded moves rebuild the molecule
        rebuilt = new_state()
        for move in decode_sequence(json.loads(json.dumps(moves)), Move):
            rebuilt.play(move)
        assert rebuilt.to_smiles() == smiles
    assert result.terminal() and search.summary()["policy_version"] == 1
    off = graph_config(algorithm="gnrpa", level=1, harvest=3, gnrpa={"iterations": 4})        # policy.use false: stored versions are ignored
    assert make_search(off, ScorerContext(protein="her2", search_depth=16), "", ScoreCache()).policy_version is None


def test_policy_config_validation_and_fingerprint():
    with pytest.raises(ValueError, match="policy.use needs"):
        Config(policy={"use": True})                                           # nmcs on the token generator
    with pytest.raises(ValueError, match="policy.use needs"):
        Config(algorithm="gnrpa", policy={"use": True})
    for bad in ({"kl_budget": 0}, {"holdout_fraction": 0.7}, {"min_molecules": 2}, {"iterations": 0}):
        with pytest.raises(ValueError):
            Config(**{"algorithm": "gnrpa", "generator": "graph", "policy": bad})
    on = Config(algorithm="gnrpa", generator="graph", policy={"use": True, "kl_budget": 0.1})
    same_search = Config(algorithm="gnrpa", generator="graph", policy={"use": True, "kl_budget": 0.4})
    assert on.fingerprint() == same_search.fingerprint()                        # the fit settings do not change the search
    assert on.fingerprint() != Config(algorithm="gnrpa", generator="graph").fingerprint()
    assert "Persistent policy" in on.describe()
    assert Config(surrogate={"target": "unidock_affinity"}, algorithm="gnrpa", generator="graph",
                  policy={"use": True}).policy_higher_is_better() is False


# ---------------------------------------------------------------------------------------- the loop
def test_a_campaign_loop_records_sequences_fits_a_policy_and_searches_from_it(graph_config, tmp_path):
    config = graph_config(algorithm="gnrpa", level=2, harvest=6, seed=1, gnrpa={"iterations": 3, "scorer": "lipinski"},
                          surrogate={"target": "fake_target", "maximize": True},
                          policy={"use": True, "min_molecules": 60, "kl_budget": 0.1},
                          paths={"buffer_dir": str(tmp_path / "buf"), "model_dir": str(tmp_path / "models"),
                                 "policy_dir": str(tmp_path / "policy")},
                          campaign={"rounds": 2, "molecules_per_round": 3, "generation_workers": 2, "bootstrap_molecules": 150,
                                    "state_dir": str(tmp_path / "state")})
    setup_process(config)
    rows = Campaign(config, [NitrogenOracle(), SaOracle()]).run()
    assert [r["kind"] for r in rows] == ["bootstrap", "search", "search"]
    assert [r.get("policy_version") for r in rows] == [1, 2, 3] and rows[1]["policy_used"] == 1 and rows[2]["policy_used"] == 2
    assert all("policy_skipped" not in r for r in rows) and 0 < rows[0]["policy_kl"] <= 0.1 * 1.15
    state = tmp_path / "state"
    sequences = json.load(open(state / "round_001" / "sequences.json"))
    assert sequences and all(isinstance(moves, list) for moves in sequences.values())
    buffer = Buffer(str(tmp_path / "buf"))
    recorded = [r for r in buffer.rows() if r["meta"].get("sequence")]
    assert len(recorded) == len(buffer) and {r["source"].split(":")[0] for r in recorded} == {"round0", "round1", "round2"}
    assert ModelStore(str(tmp_path / "policy")).latest() == 3
    assert ModelStore(str(tmp_path / "policy")).meta(3)["molecules_used"] > ModelStore(str(tmp_path / "policy")).meta(1)["molecules_used"]
    assert "policy fitted" in (state / "report.md").read_text()


def test_the_shape_table_is_fitted_only_with_a_positive_rate(graph_config, tmp_path):
    def configured(rate):
        return graph_config(algorithm="gnrpa", level=1, harvest=3, surrogate={"target": "fake_target", "maximize": True},
                            policy={"use": True, "min_molecules": 60, "kl_budget": 0.3}, paths={"policy_dir": "policy"},
                            gnrpa={"rates": {"shape": rate}})
    setup_process(configured(0.0))
    buffer = labelled_buffer(tmp_path / "buf", playouts(300, seed=1))
    shape_entries = {}
    for rate in (0.0, 0.3):
        config = configured(rate)
        setup_process(config)
        policy, meta = fit_policy(config, buffer, str(tmp_path / f"policy{rate}"))
        assert policy is not None and len(policy.w[0]) > 0
        shape_entries[rate] = len(policy.w[3])
    assert shape_entries[0.0] == 0 and shape_entries[0.3] > 0


# ------------------------------------------------------------------------------------ product target
def product_policy_config(graph_config, **policy):
    return graph_config(algorithm="gnrpa", level=1, harvest=3, surrogate={"target": "fake_target", "maximize": True},
                        product={"components": [{"scorer": "surrogate", "worst": 0, "best": 10}, {"scorer": "qed"}], "floor": 0.05},
                        policy={"use": True, "target": "product", "min_molecules": 60, "kl_budget": 0.3, **policy},
                        paths={"policy_dir": "policy"})


def test_the_product_target_multiplies_the_label_with_the_stored_columns_and_ignores_rows_that_lack_one():
    components = [("lab", 0.0, 10.0, 1.0, True), ("qed", 0.0, 1.0, 2.0, False), ("sa_score", 10.0, 1.0, 1.0, False)]
    rows = [{"values": {"qed": 0.5, "sa_score": 1.0}}, {"values": {"qed": 0.5}}, {"values": {"qed": 0.0, "sa_score": 10.0}}]
    rewards = product_rewards(components, 0.05, rows, np.array([10.0, 10.0, 10.0]))
    assert rewards[0] == pytest.approx(1.0 * 0.25 * 1.0) and np.isnan(rewards[1]) and rewards[2] == pytest.approx(0.05 ** 3)


def test_the_policy_learns_the_whole_reward_not_the_label_alone(graph_config, tmp_path):
    """The label is flat; the QED column is a signal at a given size: only the product target can learn it."""
    config = product_policy_config(graph_config)
    assert config.policy_target() == "product" and config.policy_higher_is_better() is True
    setup_process(config)
    buffer = Buffer(str(tmp_path / "buf"))
    for smiles, moves in playouts(500, seed=1):
        buffer.add(smiles, {"fake_target": 5.0, "qed": nitrogen_fraction(smiles)}, round=0, source="round0:bootstrap", meta={"sequence": moves})
    policy, meta = fit_policy(config, buffer, str(tmp_path / "policy"))
    assert policy is not None and meta["target"] == "product" and meta["molecules_used"] == 500 and meta["holdout_gain"] > 0
    fresh = np.mean([nitrogen_fraction(s) for s, _ in playouts(250, policy, seed=7)])
    prior = np.mean([nitrogen_fraction(s) for s, _ in playouts(250, None, seed=7)])
    assert fresh > prior + 0.02
    plain = graph_config(algorithm="gnrpa", level=1, harvest=3, surrogate={"target": "fake_target", "maximize": True},
                         policy={"use": True, "min_molecules": 60}, paths={"policy_dir": "policy2"})
    assert fit_policy(plain, buffer, str(tmp_path / "policy2"))[0] is None       # the flat label alone has no signal


def test_product_policy_target_validation():
    base = {"algorithm": "gnrpa", "generator": "graph", "surrogate": {"target": "genscore_mean"}}
    comps = [{"scorer": "surrogate", "worst": 10, "best": 80}, {"scorer": "sa_score"}, {"scorer": "qed"}]
    ok = Config(**base, product={"components": comps}, policy={"use": True, "target": "product"})
    assert ok.policy_components() == [("genscore_mean", 10.0, 80.0, 1.0, True), ("sa_score", 10.0, 1.0, 1.0, False),
                                      ("qed", 0.0, 1.0, 1.0, False)]
    with pytest.raises(ValueError, match="needs product.components"):
        Config(**base, product={"components": comps + [{"scorer": "lipinski"}]}, policy={"use": True, "target": "product"})
    with pytest.raises(ValueError, match="needs `worst` and `best`"):
        Config(**base, product={"components": [{"scorer": "surrogate"}, {"scorer": "qed"}]}, policy={"use": True, "target": "product"})
    with pytest.raises(ValueError, match="baseline"):
        Config(**{**base, "surrogate": {"target": "genscore_mean", "baseline": "size"}}, product={"components": comps},
               policy={"use": True, "target": "product"})


# ------------------------------------------------------------------------------------- anchored baseline
def test_the_reference_baseline_is_fixed_while_the_window_baseline_follows_the_data():
    from learning.baseline import SizeBaseline
    sizes = np.array([10] * 30 + [20] * 30)
    reference = SizeBaseline.fit(sizes, np.where(sizes == 10, 1.0, 2.0) + np.tile([-0.1, 0.1], 30), window=2, min_count=10)
    better = np.where(sizes == 10, 2.0, 3.0) + np.tile([-0.1, 0.1], 30)         # a later, better policy: +1 at every size
    anchored = policy_fit.anchored_advantages(better, sizes, reference, 3.0)
    assert anchored.min() > 0 and anchored.mean() > 1.0                           # every molecule beats the prior
    assert abs(policy_fit.advantages(better, sizes, 2, 3.0).mean()) < 1e-6        # the window baseline has lost the improvement
    assert policy_fit.anchored_advantages(reference(sizes), sizes, reference, 3.0) is None


def test_a_reference_baseline_fit_uses_the_round_zero_playouts_whatever_the_window(graph_config, tmp_path):
    config = policy_config(graph_config, baseline="reference", window_rounds=1)
    setup_process(config)
    molecules = playouts(500, seed=1)
    buffer = Buffer(str(tmp_path / "buf"))
    for k, (smiles, moves) in enumerate(molecules):
        reference = k < 200                                                      # 200 prior playouts (round 0), 300 later molecules
        value = nitrogen_fraction(smiles) * Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()
        buffer.add(smiles, {"fake_target": value}, round=0 if reference else 1, source="round0:bootstrap" if reference else "round1:top",
                   meta={"sequence": moves})
    policy, meta = fit_policy(config, buffer, str(tmp_path / "policy"))
    assert policy is not None and meta["baseline"] == "reference" and meta["molecules_used"] == 300 and meta["holdout_gain"] > 0
    assert policy_fit.reference_baseline(config, buffer) is not None
    few = Buffer(str(tmp_path / "few"))
    for smiles, moves in molecules[:300]:
        few.add(smiles, {"fake_target": 1.0}, round=1, source="round1:top", meta={"sequence": moves})
    policy, meta = fit_policy(config, few, str(tmp_path / "policy2"))
    assert policy is None and "round-0 playouts" in meta["reason"]


def test_policy_baseline_validation():
    assert Config().policy.baseline == "window"
    with pytest.raises(ValueError, match="policy.baseline"):
        Config(policy={"baseline": "mean"})
    with pytest.raises(ValueError, match="baseline_min"):
        Config(policy={"baseline_min": 1})
