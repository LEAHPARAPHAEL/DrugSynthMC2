"""evaluation: the reachability search (evaluation.reach), the distribution metrics and the driver."""

import csv
import dataclasses
import json
import os

import numpy as np
import pytest
from rdkit import Chem

from game import smiles_gen as G
from settings.config import Config
from evaluation import distribution as D
from evaluation.evaluate_generator import EvaluateConfig, run
from evaluation.reach import Target, can_build, kekule_forms


@pytest.fixture(autouse=True)
def rules_only():
    """The reachability search asks what the rules allow: n-gram pruning off (restored by conftest)."""
    G.State.PRUNING_MOVE_TR = -1.0
    G.State.NGRAMS = {}


def key(smiles):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)).split("-")[0]


def replay(tokens: str):
    """Play a token string through the real game, every token being a legal move; the final state."""
    state = G.State.new()
    assert tokens[0] == "C"
    for token in tokens[1:]:
        match = [m for m in state.legal_moves() if _token(m) == token]
        assert match, f"{token!r} is not legal after {''.join(state.tokens)}"
        state = state.clone()
        state.play(match[0])
    return state


def _token(move):
    if move.atom != " ":
        return move.atom
    if move.ring:
        return str(move.ring)
    return "=" if move.double_bond else "#" if move.triple_bond else "(" if move.open_branch else ")"


@pytest.mark.parametrize("smiles", [
    "CCCCCC", "CC(=O)NC", "c1ccccc1C", "CS(=O)(=O)NC", "FC(F)(F)c1ccccc1", "CCCCCl", "C1CCCCC1",
    "CC(=O)Nc1ccc(O)cc1", "c1ccc2ccccc2c1", "CN1CCN(CC1)c1ccccc1",
])
def test_found_solutions_are_real_legal_sequences_of_the_molecule(smiles):
    result = can_build(smiles, node_limit=20000)
    assert result.built, result.reason
    state = replay(result.tokens)
    assert state.is_complete()
    assert key(state.to_smiles()) == key(smiles)
    assert state.terminal() == result.terminal


def test_terminal_means_a_playout_can_end_there():
    assert can_build("CCCCCl").terminal                 # ends on a chlorine: no free valence
    assert not can_build("CCCCCC").terminal             # ends on a methyl: more atoms can always be added
    assert not can_build("CCO").terminal                # ... or an OH


def test_static_reasons():
    assert "ring of 3 atoms" in can_build("C1CC1").reason
    assert "charged atom" in can_build("CCCCC[N+](=O)[O-]").reason
    assert "element Br" in can_build("CCCCCBr").reason
    assert "bond O-S order 1" in can_build("CCCCOS(=O)(=O)CC").reason     # the bond table has no single O-S bond
    assert can_build("CCCCCBr").nodes == 0                                # found without searching


def test_the_search_budget_gives_an_undecided_answer_not_a_wrong_one():
    steroid = "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O"
    result = can_build(steroid, node_limit=300)
    assert not result.built and result.reason == "search-limit"
    # with four rings open at once the game can build it (two are not enough): the same search finds it
    G.State.MAX_OPEN_RINGS = 4
    assert can_build(steroid, node_limit=20000).built


def test_the_pruning_must_be_off():
    G.State.PRUNING_MOVE_TR = 0.001
    with pytest.raises(ValueError, match="pruning"):
        can_build("CCCCCC")


def test_every_kekule_form_is_tried():
    assert len(kekule_forms("c1ccccc1")) == 2
    assert len(kekule_forms("c1ccc2ccccc2c1")) == 3
    assert len(kekule_forms("CCCC")) == 1
    benzene = [{(a, b): o for a, b, o in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble()))
                                         for b in m.GetBonds())} for m in kekule_forms("c1ccccc1")]
    assert benzene[0] != benzene[1]


def test_groups_and_symmetry_of_the_target():
    target = Target(Chem.MolFromSmiles("CS(=O)(=O)c1ccc(C(F)(F)F)cc1Cl"))
    tokens = sorted(t for t in target.group if t)
    assert tokens == ["L", "U", "W"]
    assert target.can_end_in_terminal_state()
    # the two ortho carbons of a para-substituted phenyl are interchangeable until one of them is written
    phenyl = Target(Chem.MolFromSmiles("CC(C)c1ccc(C)cc1"))
    assert len(phenyl.representatives([0, 2], 0)) == 1


# ---------------------------------------------------------------- distribution metrics

def test_ks_distance():
    assert D.ks_distance([1, 2, 3], [1, 2, 3]) == 0.0
    assert D.ks_distance([1, 2, 3], [10, 11, 12]) == 1.0
    assert 0 < D.ks_distance([1, 2, 3, 4], [3, 4, 5, 6]) < 1


def test_descriptors_and_groups():
    values = D.descriptors(D.parse("CC(=O)Nc1ccccc1"))
    assert values["heavy atoms"] == 10 and values["rings"] == 1 and values["aromatic rings"] == 1
    assert values["group: amide"] == 1.0 and values["has 6-ring"] == 1.0 and values["has 5-ring"] == 0.0
    assert D.descriptors(D.parse("C1CCCCC1"))["aromatic rings"] == 0
    # the same molecule in Kekule form is perceived as aromatic: the metrics do not depend on the spelling
    assert D.descriptors(D.parse("CC(=O)NC1=CC=CC=C1")) == values


def test_environments_and_unseen_share():
    reference = [D.parse(s) for s in ["CCCCO", "CCCCCO", "CCCCCCO", "CCCN"]]
    counts = D.environment_counts(reference)
    assert counts[("O", 0, 1, ((1.0, "C"),))] == 3          # a hydroxyl on carbon, in three molecules
    clean = D.unseen_environments([D.parse("CCCCCCCO")], counts, min_count=3)
    assert clean["share"] == 0.0
    odd = D.unseen_environments([D.parse("CCCCCCCS")], counts, min_count=3)     # a thiol: no reference has one
    assert odd["share"] == 1.0 and any(text.startswith("S") for text, _ in odd["most_common"])


def test_novelty():
    molecules = [D.parse(s) for s in ["CCOC(=O)c1ccccc1", "CCCCCCCCN", "c1ccc2ccccc2c1O", "CC(=O)Nc1ccc(O)cc1"]]
    fps = D.fingerprints(molecules)
    own = D.nearest_similarity(fps, fps, leave_one_out=True)
    assert (own < 1.0).all()                                 # itself is excluded
    assert D.nearest_similarity(fps[:1], fps)[0] == 1.0      # a copy has similarity 1
    summary = D.novelty_summary(np.array([0.95, 0.8, 0.3]))
    assert summary["share >= 0.9"] == pytest.approx(1 / 3) and summary["share < 0.4"] == pytest.approx(1 / 3)


def test_compare_rows():
    reference = [D.descriptors(D.parse(s)) for s in ["CCCCCC", "CCCCCCC", "c1ccccc1C"]]
    generated = [D.descriptors(D.parse(s)) for s in ["CCCCCC", "CCCCCCCC"]]
    rows = {r["name"]: r for r in D.compare(reference, generated)}
    assert rows["heavy atoms"]["reference_mean"] == pytest.approx(20 / 3)
    assert rows["heavy atoms"]["generated_mean"] == 7.0
    assert 0 <= rows["heavy atoms"]["ks"] <= 1


# ---------------------------------------------------------------- driver

def test_config_yaml_matches_the_defaults_and_rejects_unknown_keys(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert EvaluateConfig.from_yaml(os.path.join(root, "configs", "evaluate.yml")) == EvaluateConfig()
    path = tmp_path / "bad.yml"
    path.write_text("sample_size: 5\n")
    with pytest.raises(ValueError, match="unknown key"):
        EvaluateConfig.from_yaml(str(path))
    with pytest.raises(ValueError, match="variant"):
        EvaluateConfig(variants=[{"title": "x"}])


def test_end_to_end_on_a_few_molecules(tmp_path):
    reference = tmp_path / "reference.csv"
    smiles = ["CCCCCC", "CC(=O)Nc1ccc(O)cc1", "CS(=O)(=O)NCCCC", "c1ccc2ccccc2c1", "CCCCOS(=O)(=O)CC", "CCCCCBr", "CCCCCCl"]
    reference.write_text("smiles\n" + "\n".join(smiles) + "\n")
    out = tmp_path / "out"
    config = EvaluateConfig(reference=str(reference), output_dir=str(out), reach_sample=None, reach_node_limit=3000,
                            workers=2, generate_count=12, heuristic_weights=[0.0], novelty_sample=6,
                            variants=[{"name": "as configured", "game": {}}, {"name": "ring 3-8", "game": {"min_ring_len": 3, "max_ring_len": 8}}])
    summary = run(config)
    reach = summary["reachability"]["as configured"]
    assert reach["molecules"] == 7
    assert reach["built"] == pytest.approx(5 / 7)                  # the sulfonate ester has an O-S single bond; Br is not in the vocabulary
    assert dict(reach["reasons"])["element Br (not in the vocabulary)"] == 1
    assert summary["generated"]["0.0"]["valid"] == 1.0
    for name in ("report.md", "summary.json", "reachability.csv", "generated_w0.0.csv"):
        assert (out / name).exists()
    rows = list(csv.DictReader(open(out / "reachability.csv")))
    assert {r["variant"] for r in rows} == {"as configured", "ring 3-8"} and len(rows) == 14
    assert json.load(open(out / "summary.json"))["reference_size"] == 7
    assert "## 1. Reachability" in (out / "report.md").read_text()
    # the game settings of the process are back to the configured ones afterwards
    assert G.State.MIN_RING_LEN == Config().game.min_ring_len
