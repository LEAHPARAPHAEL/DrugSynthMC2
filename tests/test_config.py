"""Config / config files: per-level scorer resolution, validation, defaults, YAML loading."""

import dataclasses
import sys

import pytest

from settings.config import Config, find_config, resolve_level_scorers


# ---- the owner's resolution rule: level 1 = lipinski, an unnamed level inherits the one below

def test_resolution_examples():
    assert resolve_level_scorers(3, {}) == ["lipinski"] * 3
    assert resolve_level_scorers(3, {2: "aizynthfinder"}) == ["lipinski", "aizynthfinder", "aizynthfinder"]
    assert resolve_level_scorers(3, {1: "vina", 2: "aizynthfinder", 3: "lipinski"}) == [
        "vina", "aizynthfinder", "lipinski"]
    assert resolve_level_scorers(4, {1: "vina", 4: "lipinski"}) == ["vina", "vina", "vina", "lipinski"]
    assert resolve_level_scorers(1, None) == ["lipinski"]


def test_resolution_errors():
    with pytest.raises(ValueError, match="level"):
        resolve_level_scorers(2, {3: "vina"})                    # level 3 named with level: 2
    with pytest.raises(ValueError, match="unknown scorer"):
        resolve_level_scorers(2, {1: "docking"})
    with pytest.raises(ValueError):
        resolve_level_scorers(2, {0: "vina"})


def _load(tmp_path, text):
    path = tmp_path / "c.yml"
    path.write_text(text)
    return Config.from_yaml(str(path))


def test_example_configs(tmp_path):
    cfg = _load(tmp_path, "algorithm: nmcs\nlevel: 3\nlevel_scorers: {1: vina, 2: aizynthfinder, 3: lipinski}\n")
    assert cfg.resolved_level_scorers() == ["vina", "aizynthfinder", "lipinski"]
    assert _load(tmp_path, "level: 3\n").resolved_level_scorers() == ["lipinski"] * 3
    assert _load(tmp_path, "level: 3\nlevel_scorers: {2: aizynthfinder}\n").resolved_level_scorers() == [
        "lipinski", "aizynthfinder", "aizynthfinder"]
    cfg = _load(tmp_path, "algorithm: nrpa\nlevel: 2\nscorer: vina\n")
    assert cfg.algorithm == "nrpa" and cfg.scorer == "vina"
    assert _load(tmp_path, "algorithm: nrpa\n").scorer == "vina"            # default
    assert _load(tmp_path, "").level == 4                                    # an empty file = the defaults
    assert _load(tmp_path, "level_scorers: {'1': vina}\nlevel: 2\n").resolved_level_scorers() == ["vina", "vina"]


def test_config_errors(tmp_path):
    with pytest.raises(ValueError, match="level 3"):
        _load(tmp_path, "level: 2\nlevel_scorers: {3: vina}\n")
    with pytest.raises(ValueError, match="unknown scorer"):
        _load(tmp_path, "level_scorers: {1: dock}\n")
    with pytest.raises(ValueError, match="Unknown key"):
        _load(tmp_path, "method: nrpa\n")                                   # an old name
    with pytest.raises(ValueError, match="only apply to algorithm nmcs"):
        _load(tmp_path, "algorithm: nrpa\nlevel_scorers: {1: vina}\n")
    with pytest.raises(ValueError, match="only apply to algorithm nrpa"):
        _load(tmp_path, "scorer: vina\n")
    with pytest.raises(ValueError, match="prune_ratio"):
        _load(tmp_path, "prune_playouts: 2\n")
    with pytest.raises(ValueError, match="mapping"):
        _load(tmp_path, "- a\n- b\n")


def test_nmcs_defaults_and_pruning_defaults():
    cfg = Config(level=2)
    assert (cfg.width, cfg.tie_break, cfg.result, cfg.pruning) == (0, "none", "best-terminal", False)
    assert cfg.secondary_scorer_name() == "lipinski"
    lazy = Config(level=2, prune_ratio=0.5)
    assert (lazy.prune_playouts, lazy.prune_window) == (1, 0)
    assert Config(level=2, level_scorers={1: "vina"}, best_secondary_scorer="aizynthfinder"
                  ).secondary_scorer_name() == "aizynthfinder"
    with pytest.raises(ValueError, match="best-terminal"):
        Config(level=2, result="frame-best", best_secondary_scorer="vina")
    with pytest.raises(ValueError):
        Config(tie_break="random")


def test_default_yml_is_the_defaults():
    """configs/default.yml documents every key with its default: it must stay in step with Config()."""
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert Config.from_yaml(os.path.join(root, "configs", "default.yml")) == Config()


def test_every_shipped_config_loads():
    import glob
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    names = [f for f in glob.glob(os.path.join(root, "configs", "*.yml"))
             if not f.endswith(("aizynth_config.yml", "compare.yml", "standardize.yml", "evaluate.yml", "evaluate_graph.yml", "quality.yml", "recall_graph.yml", "surrogate_offline.yml"))]
    assert len(names) >= 6
    for path in names:
        Config.from_yaml(path)


def test_game_settings(tmp_path):
    """The rules of the game are configuration: token budget, ring opening valence, open rings, bond table."""
    game = Config().game
    assert (game.max_tokens, game.ring_open_min_valence, game.max_open_rings, game.shortcuts_use_bond_table) == (60, 3, 2, True)
    cfg = _load(tmp_path, "game: {max_tokens: 25, ring_open_min_valence: 4, max_open_rings: 1, shortcuts_use_bond_table: false}\n")
    assert (cfg.game.max_tokens, cfg.game.ring_open_min_valence, cfg.game.max_open_rings,
            cfg.game.shortcuts_use_bond_table) == (25, 4, 1, False)
    for bad in ("max_tokens: 0", "ring_open_min_valence: 2", "ring_open_min_valence: 5", "max_open_rings: 0", "max_open_rings: 5"):
        with pytest.raises(ValueError, match="game\\."):
            _load(tmp_path, f"game: {{{bad}}}\n")
    assert Config(game={"max_tokens": 10}).fingerprint() != Config().fingerprint()   # a checkpoint resumes under the same rules


def test_sections_override_per_key(tmp_path):
    cfg = _load(tmp_path, "vina: {gpu_threads: 4}\npaths: {result_dir: out}\ngame: {max_ring_len: 6}\n")
    assert cfg.vina.gpu_threads == 4 and cfg.vina.timeout == Config().vina.timeout    # the other keys keep their default
    assert cfg.paths.result_dir == "out" and cfg.paths.proteins_dir == "data/proteins"
    assert cfg.game.max_ring_len == 6 and cfg.game.min_ring_len == 5
    cfg = _load(tmp_path, "vina:\n  receptor_files: {foo: foo_rec.pdbqt}\n")
    from settings.config import DEFAULT_RECEPTOR_FILES
    assert cfg.vina.receptor_files == {**DEFAULT_RECEPTOR_FILES, "foo": "foo_rec.pdbqt"}
    assert cfg.vina.receptor_files["ar"] == "ar_2am9.pdbqt"
    with pytest.raises(ValueError, match="Unknown key.*vina"):
        _load(tmp_path, "vina: {gpu_thread: 4}\n")
    with pytest.raises(ValueError, match="aizynthfinder"):
        _load(tmp_path, "aizynthfinder: {stock: ''}\n")
    assert Config(vina={"gpu_threads": 2}).vina.gpu_threads == 2          # a section may be a plain mapping


def test_ngrams_file_is_looked_up_in_the_ngrams_dir():
    assert Config().ngrams_path() == "data/ngrams/ngram_db_app_inv.json"
    assert Config(ngrams_file="x.json", paths={"ngrams_dir": "d"}).ngrams_path() == "d/x.json"
    assert Config(ngrams_file="/abs/x.json").ngrams_path() == "/abs/x.json"          # an absolute path is kept
    with pytest.raises(ValueError, match="ngrams_file"):
        Config(ngrams_file="")


def test_run_settings_validate():
    assert Config().count == 1000 and Config().checkpoint is False
    for bad in ({"count": 0}, {"workers": 0}, {"max_consecutive_failures": 0}, {"checkpoint_interval": 0}):
        with pytest.raises(ValueError):
            Config(**bad)


def test_find_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "mine.yml").write_text("level: 2\n")
    (tmp_path / "other.yml").write_text("level: 3\n")
    assert find_config("other.yml") == "other.yml"
    assert find_config("mine") == "configs/mine.yml" and find_config("mine.yml") == "configs/mine.yml"
    assert Config.from_yaml("mine").level == 2
    with pytest.raises(FileNotFoundError, match="nothing"):
        find_config("nothing")


def test_describe_lists_every_level():
    text = Config(level=3, level_scorers={2: "aizynthfinder"}).describe()
    assert "level 3: aizynthfinder (inherited)" in text and "level 2: aizynthfinder (set)" in text
    assert "level 1: lipinski (default)" in text
    assert "Molecules:  1000" in text and "data/ngrams/ngram_db_app_inv.json" in text


def test_width_sampling_is_validated_and_only_in_the_fingerprint_when_not_default():
    assert Config().width_sampling == "uniform" and "width_sampling" not in Config().fingerprint()
    assert Config(width=8, width_sampling="prior").fingerprint()["width_sampling"] == "prior"
    with pytest.raises(ValueError, match="width_sampling must be one of"):
        Config(width=8, width_sampling="best")
    with pytest.raises(ValueError, match="needs width > 0"):
        Config(width_sampling="prior")
    with pytest.raises(ValueError, match="nmcs"):
        Config(algorithm="nrpa", width_sampling="prior")


def test_fingerprint_ignores_timeout_and_run_only():
    base = Config(level=2, level_scorers={1: "vina"})
    assert base.fingerprint() == Config(level=2, level_scorers={1: "vina"}, timeout=5.0, run=9, count=3).fingerprint()
    assert base.fingerprint() != Config(level=2, level_scorers={1: "aizynthfinder"}).fingerprint()
    assert base.fingerprint() != Config(level=2, level_scorers={1: "vina"}, width=3).fingerprint()
    assert Config(algorithm="nrpa").fingerprint() != Config(algorithm="nrpa", nrpa_iterations=5).fingerprint()


def test_launchers_take_only_config(monkeypatch):
    import main.compare_methods as cm
    import main.run_search as rs

    for module in (rs, cm):
        monkeypatch.setattr(sys, "argv", ["x", "--level", "2"])           # every other flag is gone
        with pytest.raises(SystemExit) as e:
            module.parse_args()
        assert e.value.code == 2
    monkeypatch.setattr(sys, "argv", ["x", "--config", "nrpa"])
    assert rs.build_config(rs.parse_args()).algorithm == "nrpa"           # a name of configs/ works
    monkeypatch.setattr(sys, "argv", ["x"])
    assert rs.build_config(rs.parse_args()) == Config()                   # no file: the defaults


def test_default_workers_are_limited_by_memory_when_aizynthfinder_is_used(monkeypatch):
    from settings import config as C

    monkeypatch.setattr(C, "cpu_count", lambda: 12)
    monkeypatch.setattr(C, "available_memory_gb", lambda: 14.0)
    az = Config(level=2, level_scorers={2: "aizynthfinder"})
    assert az.pool_size() == 2 and "limited by memory" in az.describe()      # 14 * 0.8 // 5
    assert Config(level=2).pool_size() == 12                                  # no AiZynthFinder: CPU count
    assert Config(algorithm="nrpa", scorer="aizynthfinder").pool_size() == 2
    big = Config(level=2, level_scorers={2: "aizynthfinder"}, workers=12)
    assert big.pool_size() == 12 and "WARNING" in big.describe()              # an explicit value is kept, with a warning
    monkeypatch.setattr(C, "available_memory_gb", lambda: 1.0)
    assert az.pool_size() == 1                                                # never below 1
    monkeypatch.setattr(C, "available_memory_gb", lambda: None)
    assert az.pool_size() == 12                                               # unknown memory: no limit


def test_run_name_comes_from_the_file_and_keeps_run_folders_apart(tmp_path):
    (tmp_path / "exp_a.yml").write_text("protein: her2\n")
    (tmp_path / "exp_b.yml").write_text("protein: her2\nname: custom\n")
    a, b = Config.from_yaml(str(tmp_path / "exp_a.yml")), Config.from_yaml(str(tmp_path / "exp_b.yml"))
    assert (a.run_name, b.run_name, Config().run_name) == ("exp_a", "custom", "default")
    assert a.run_path(a.paths.model_dir) == "data/models/her2/exp_a" and b.run_path(b.paths.buffer_dir) == "data/buffers/her2/custom"
    assert a.run_path(a.campaign.state_dir) == "campaign/her2/exp_a"
    assert a.fingerprint() == b.fingerprint() and a == Config(protein="her2")           # the name is not part of what a run is
    for bad in ("a/b", "", "has space", "x" * 3 + "?"):
        with pytest.raises(ValueError, match="name must be"):
            Config(name=bad)
