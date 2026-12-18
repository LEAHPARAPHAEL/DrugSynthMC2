"""run_search.run_molecule / compare_methods wiring: every algorithm receives the
right scorers (fake ones injected through the scorer registry)."""

import os
import random

import pytest

from settings.config import Config
from game import smiles_gen as G
from scoring import registry

import helpers

CONFIGS = {
    # (config, scorers that must be called during the search)
    "nmcs_synth": (dict(level=2, level_scorers={1: "aizynthfinder", 2: "lipinski"}), {"aizynthfinder"}),
    "nmcs_vina": (dict(level=1, level_scorers={1: "vina"}), {"vina"}),
    "lazy": (dict(level=1, level_scorers={1: "aizynthfinder"}, prune_ratio=0.5, tie_break="lipinski",
                  result="frame-best"), {"aizynthfinder"}),
    "nrpa": (dict(algorithm="nrpa", level=1), {"vina"}),
}


@pytest.fixture
def counting_scorers(monkeypatch):
    made = {}

    def factory(name, cls):
        def make(ctx):
            scorer = helpers.CountingScorer(cls())
            scorer.ctx = ctx
            made.setdefault(name, []).append(scorer)
            return scorer
        return make

    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", factory("aizynthfinder", helpers.FakeSynthScorer))
    monkeypatch.setitem(registry._FACTORIES, "vina", factory("vina", helpers.FakeDockingScorer))
    from search import nmcs
    monkeypatch.setattr("settings.config.cpu_count", lambda: 1)
    return made


@pytest.mark.parametrize("name", CONFIGS)
def test_run_molecule_wires_scorers(name, counting_scorers):
    import main.run_search as rs

    kwargs, expected = CONFIGS[name]
    random.seed(3)
    config = Config(protein="ar", search_depth=7, **kwargs)
    rs.run_molecule(config, G.State.new(), f"wire_{name}", o_to_c_target=0.1, n_to_c_target=0.2)

    for scorer_name in expected:
        assert sum(s.calls for s in counting_scorers[scorer_name]) > 0   # the search objective was used
    # the scorers are built with the explicit depth, protein and targets of the run
    for scorers in counting_scorers.values():
        for scorer in scorers:
            assert scorer.ctx.search_depth == 7 and scorer.ctx.protein == "ar"
            assert (scorer.ctx.o_to_c_target, scorer.ctx.n_to_c_target) == (0.1, 0.2)


def test_run_molecule_writes_result_row(counting_scorers):
    import main.run_search as rs

    random.seed(1)
    config = Config(protein="ar", level=1, level_scorers={1: "aizynthfinder"})
    result = rs.run_molecule(config, G.State.new(), "row_test")
    if result is not None:  # RDKit may reject the random molecule
        row = open("result/row_test.csv").read().split()
        assert len(row) == 4 and row[1] == result[0]


def test_failed_final_docking_is_not_a_success(counting_scorers, monkeypatch):
    import main.run_search as rs

    docked = []

    class FailingDocking(helpers.FakeDockingScorer):
        def score(self, state):
            docked.append(state.to_smiles())
            return 1000.0

    monkeypatch.setitem(registry._FACTORIES, "vina", lambda ctx: FailingDocking())
    config = Config(protein="ar", level=1, level_scorers={1: "aizynthfinder"})
    for seed in range(1, 30):  # some random molecules are rejected by RDKit before docking
        random.seed(seed)
        assert rs.run_molecule(config, G.State.new(), "fail_test") is None
        if docked:
            break
    assert docked, "no seed reached the final docking"
    assert not os.path.exists("result/fail_test.csv")


def test_compare_methods_evaluates_with_both_scorers(counting_scorers):
    import main.compare_methods as cm

    ctx = registry.ScorerContext(protein="ar")
    vina, synth = registry.make_scorer("vina", ctx), registry.make_scorer("aizynthfinder", ctx)
    st = helpers.playout(1, 0.0)
    synthesizable, dockable, s, kd = cm.evaluate_molecule(st, vina, synth)
    assert s == helpers.fake_score(st.to_smiles())
    assert kd < 0 and dockable and synthesizable == (s < 1.0)


def test_compare_presets_are_layered_over_the_shared_settings(tmp_path):
    import main.compare_methods as cm
    import pytest

    (tmp_path / "a.yml").write_text("algorithm: nmcs\nlevel: 2\nlevel_scorers: {1: aizynthfinder}\n")
    (tmp_path / "b.yml").write_text("algorithm: nrpa\nlevel: 2\ncount: 7\n")
    shared = tmp_path / "cmp.yml"
    shared.write_text(f"count: 3\nheuristic_weight: 0.5\npaths: {{result_dir: out}}\n"
                      f"presets: [{tmp_path}/a.yml, {tmp_path}/b.yml]\n")

    class Args:
        config = str(shared)

    configs = dict(cm.build_configs(Args))
    assert set(configs) == {"a", "b"}
    assert configs["a"].count == 3 and configs["b"].count == 7              # a preset may set its own count
    assert configs["a"].heuristic_weight == configs["b"].heuristic_weight == 0.5   # shared key reaches every preset
    assert configs["a"].paths.result_dir == configs["b"].paths.result_dir == "out"
    assert configs["a"].resolved_level_scorers() == ["aizynthfinder"] * 2
    assert configs["b"].scorer == "vina"

    (tmp_path / "c.yml").write_text("vina: {gpu_threads: 1}\n")               # process-wide: not allowed in a preset
    shared.write_text(f"presets: [{tmp_path}/c.yml]\n")
    with pytest.raises(ValueError, match="shared by all presets"):
        cm.build_configs(Args)

    class NoFile:
        config = None
    assert [name for name, _ in cm.build_configs(NoFile)] == ["nmcs", "lazy_nmcs", "nrpa"]
