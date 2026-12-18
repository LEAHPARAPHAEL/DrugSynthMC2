"""State-level optimisations: clone(), memoised SMILES, move priors, pickling."""

import pickle
import random

import pytest

from game import smiles_gen as G

import helpers


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setattr(G.State, "NGRAMS", helpers.build_ngram_table())


def _walk(seed, steps):
    random.seed(seed)
    st = G.State.new()
    for _ in range(steps):
        moves = st.legal_moves()
        if not moves:
            break
        st.play(moves[int(len(moves) * random.random())])
    return st


def test_move_log_priors_match_heuristic(table):
    for seed in range(15):
        st = _walk(seed, seed % 9)
        moves, priors = st.legal_moves(), st.move_log_priors()
        assert len(moves) == len(priors)
        assert priors == [st.heuristic(m) for m in moves]


def test_move_log_priors_without_pruning(table, monkeypatch):
    monkeypatch.setattr(G.State, "PRUNING_MOVE_TR", -1.0)
    st = _walk(3, 4)
    assert st.move_log_priors() == [st.heuristic(m) for m in st.legal_moves()]


def test_clone_is_independent_and_equal(table):
    st = _walk(2, 6)
    st.to_smiles(); st.legal_moves()                     # warm the memos
    other = st.clone()
    assert other.to_smiles() == st.to_smiles() and other.legal_moves() == st.legal_moves()
    other.play(other.legal_moves()[0])
    assert len(other.tokens) == len(st.tokens) + 1 and len(other.seq) == len(st.seq) + 1
    assert other.to_smiles() != st.to_smiles()           # the memo was reset by play()
    assert st.legal_moves() == _walk(2, 6).legal_moves()  # the original is untouched


def test_pickle_drops_memos_but_keeps_the_game(table):
    st = _walk(4, 5)
    st.legal_moves(); st.to_smiles()
    clone = pickle.loads(pickle.dumps(st))
    assert clone._legal_cache is None and clone._smiles_cache is None
    assert clone.to_smiles() == st.to_smiles() and clone.legal_moves() == st.legal_moves()
