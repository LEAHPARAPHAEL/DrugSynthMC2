"""The graph generator plugged into the engines: config keys, setup_process, NMCS, NRPA, pool workers, Lipinski."""

import csv
import os

import pytest

from graphgame.state import GraphState
from scoring import registry
from scoring.cache import ScoreCache
from search import pool
from search.base import make_search, new_state, setup_process
from settings.config import Config

import helpers

REFERENCE = os.path.join(os.path.dirname(__file__), "..", "data", "drugs", "standardized.csv")
pytestmark = pytest.mark.skipif(not os.path.isfile(REFERENCE), reason="data/drugs/standardized.csv missing")


@pytest.fixture(scope="module")
def graph_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("graph")
    with open(REFERENCE, newline="") as src, open(folder / "ref.csv", "w", newline="") as dst:
        rows = list(csv.DictReader(src))[:700]
        writer = csv.DictWriter(dst, fieldnames=["smiles"])
        writer.writeheader()
        writer.writerows({"smiles": r["smiles"]} for r in rows)
    return folder


@pytest.fixture
def graph_config(graph_dir):
    saved = {n: getattr(GraphState, n) for n in ("MODEL", "CFG", "CAPS", "UNITS", "PRIOR")}
    graph = {"reference": str(graph_dir / "ref.csv"), "cache_dir": str(graph_dir / "cache"), "max_mol_weight": 400.0}
    yield lambda **kw: Config(generator="graph", graph=dict(graph, **kw.pop("graph", {})), **kw)
    for n, v in saved.items():
        setattr(GraphState, n, v)


def test_graph_section_and_generator_key(graph_config):
    config = graph_config(level=2)
    assert config.generator == "graph" and config.graph.min_count == 3
    assert "Generator:  graph" in config.describe()
    assert config.fingerprint() != Config(level=2).fingerprint()
    with pytest.raises(ValueError):
        Config(generator="smiles")
    with pytest.raises(ValueError):
        Config(graph={"nonsense": 1})


def test_setup_process_fits_once_and_caches(graph_config, graph_dir):
    config = graph_config()
    setup_process(config)
    assert GraphState.PRIOR is not None
    files = sorted(os.listdir(graph_dir / "cache"))
    assert [f.split("_")[0] for f in files] == ["model", "prior"]
    mtimes = [os.path.getmtime(graph_dir / "cache" / f) for f in files]
    setup_process(config)                                    # second start: read, not fitted again
    assert mtimes == [os.path.getmtime(graph_dir / "cache" / f) for f in files]
    assert new_state().__class__ is GraphState
    # another rule = another prior file, the model file is shared
    setup_process(graph_config(graph={"max_mol_weight": 500.0}))
    assert len(os.listdir(graph_dir / "cache")) == 3


def test_no_prior_means_uniform(graph_config):
    setup_process(graph_config(graph={"use_prior": False}))
    assert GraphState.PRIOR is None
    state = new_state()
    assert set(state.move_log_priors()) == {0.0}


def test_missing_reference_is_a_clear_error(graph_config, tmp_path):
    with pytest.raises(FileNotFoundError, match="graph.reference"):
        setup_process(graph_config(graph={"reference": str(tmp_path / "nope.csv"), "cache_dir": str(tmp_path / "c")}))


def test_move_types_and_lipinski(graph_config):
    import random
    from scoring.lipinski import LipinskiScorer
    from search.base import playout
    setup_process(graph_config())
    state = playout(new_state(), 1.0, random.Random(3))
    assert state.seq and all(0 <= m.move_type < 16 for m in state.seq)
    assert state.clone().seq == state.seq and state.clone().seq is not state.seq
    assert LipinskiScorer().score(state) > -2.0               # a valid molecule, scored through the graph counts


def test_nmcs_level2_on_graph_states(graph_config, monkeypatch):
    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: helpers.FakeSynthScorer())
    config = graph_config(level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}, width=3, workers=1)
    setup_process(config)
    s = make_search(config, registry.ScorerContext(protein="ar"), "g", ScoreCache())
    final = s.run(new_state())
    assert final.terminal() and final.is_complete()
    from utils.smiles_utils import get_valid_smiles
    assert get_valid_smiles(final)


def test_nrpa_runs_on_graph_states(graph_config):
    config = graph_config(algorithm="nrpa", scorer="lipinski", level=1, nrpa_iterations=2, nrpa_max_molecule_calls=40, workers=1)
    setup_process(config)
    s = make_search(config, registry.ScorerContext(protein="ar"), "gn", ScoreCache())
    assert s.run(new_state()).to_smiles()


def test_pool_workers_install_the_graph_generator(graph_config, monkeypatch):
    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: helpers.FakeSynthScorer())
    config = graph_config(level=1, level_scorers={1: "aizynthfinder"}, workers=2)
    setup_process(config)
    p = pool.get_pool(2, None)
    try:
        flags = p.map(_worker_has_prior, range(2))
    finally:
        pool.close_pool()
    assert flags == [True, True]


def _worker_has_prior(_):
    return GraphState.PRIOR is not None


def test_gnrpa_keys_its_policy_by_signature_and_focus_environment(graph_config):
    import random
    from search.base import playout
    setup_process(graph_config())
    start = new_state()
    keys = start.policy_codes(start.legal_moves())
    assert len(keys) == len(start.legal_moves()) and all(k[0] == k[1] == k[2] == k[3] and k[0][0] == "start" for k in keys)
    rng = random.Random(4)
    for _ in range(5):
        state = new_state()
        while not state.terminal():
            moves = state.legal_moves()
            keys = state.policy_codes(moves)
            assert len(keys) == len(moves)
            for move, (g, c, f, s) in zip(moves, keys):
                if move.kind == "stop":
                    assert g == ("stop",) and c[0] == f[0] == "stop" and s[0] == ("stop",)
                elif move.kind == "start":
                    assert g == c == f == s
                else:
                    assert f[1] == g and c[1] == g                    # (context, signature): the signature is shared by the three keys
                    assert s[0][0] == g[0] and len(s[1]) == 2          # (kind of move, (size bucket, ring bucket))
                    assert f[0][:2] == c[0][:2] if c[0] else True      # the coarse context is the full one without its neighbours
            state.play(rng.choice(moves))


def test_gnrpa_runs_on_graph_states(graph_config):
    config = graph_config(algorithm="gnrpa", level=2, workers=1, harvest=3, gnrpa={"scorer": "lipinski", "iterations": 3})
    setup_process(config)
    s = make_search(config, registry.ScorerContext(protein="ar"), "gg", ScoreCache())
    final = s.run(new_state())
    assert final.terminal() and final.is_complete()
    assert s.summary()["playouts"] == 9 and 1 <= len(s.harvest_list()) <= 3


# ------------------------------------------------------------------ the shape table of the GNRPA policy

def test_the_shape_key_is_the_kind_of_move_with_coarse_features_of_the_whole_molecule(graph_config):
    import random
    from bisect import bisect_right
    setup_process(graph_config())
    edges = GraphState.CFG.shape_bins
    assert GraphState.CFG.shape_features == ["size", "rings"]
    rng, seen = random.Random(2), set()
    for _ in range(6):
        state = new_state()
        while not state.terminal():
            moves = state.legal_moves()
            expected = (bisect_right(edges["size"], len(state.el)), bisect_right(edges["rings"], len(state.rings)))
            for move, key in zip(moves, state.policy_codes(moves)):
                if state.el:
                    assert key[3][1] == expected                                  # the same buckets for every move of a state
                    seen.add(key[3])
            state.play(rng.choice(moves))
    assert 0 < len({k[0] for k in seen}) <= 30 and len(seen) < 300               # a small table, not one key per context


def test_shape_features_are_configurable_and_validated(graph_config):
    setup_process(graph_config(graph={"shape_features": []}))
    state = new_state()
    state.play(state.legal_moves()[0])
    assert all(key[3][1] == () for key in state.policy_codes(state.legal_moves()))        # kind of move only
    setup_process(graph_config(graph={"shape_features": ["size", "rings", "aromatic", "frontier"]}))
    state = new_state()
    state.play(state.legal_moves()[0])
    assert all(len(key[3][1]) == 4 for key in state.policy_codes(state.legal_moves()))
    for bad in ({"shape_features": ["weight"]}, {"shape_bins": {"size": [10, 5]}}, {"shape_bins": {"mass": [1]}},
                {"shape_bins": {"size": [1.5]}}, {"shape_features": "size"}):
        with pytest.raises(ValueError):
            graph_config(graph=bad)
    assert Config(generator="graph", graph={"shape_bins": {"size": [12]}}).graph.shape_bins["rings"] == [1, 2, 3]   # merged with the defaults
