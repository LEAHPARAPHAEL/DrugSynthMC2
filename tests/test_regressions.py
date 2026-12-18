"""Regression tests for the 2026-12-02/03 blocker and correctness-bug fixes
(see the change log in CLAUDE.md). Each test names the bug it guards."""

import collections, logging, math, os, random, sys, time
import pytest
logging.disable(logging.CRITICAL)

# ---------- config / cli
def test_config_validates_algorithm():
    from settings.config import Config
    with pytest.raises(ValueError, match="Unknown algorithm"):
        Config(algorithm="bogus")
    open("bad.yml", "w").write("algorithm: nrp\n")
    with pytest.raises(ValueError, match="Unknown algorithm"):
        Config.from_yaml("bad.yml")
    open("ok.yml", "w").write("algorithm: nrpa\n")
    assert Config.from_yaml("ok.yml").algorithm == "nrpa"

def test_cli_strict_and_config_file(monkeypatch, capsys):
    import main.run_search as rs, main.compare_methods as cm
    monkeypatch.setattr(sys, "argv", ["x", "--levl", "5"])
    with pytest.raises(SystemExit) as e: rs.parse_args()
    assert e.value.code == 2
    open("r.yml", "w").write("heuristic_weight: 0.5\ntimeout: 30\nlevel: 2\n")
    monkeypatch.setattr(sys, "argv", ["x", "--config", "r.yml"])
    cfg = rs.build_config(rs.parse_args())
    assert (cfg.heuristic_weight, cfg.timeout, cfg.level) == (0.5, 30.0, 2)
    open("p.yml", "w").write("algorithm: nmcs\n")
    open("cmp.yml", "w").write("heuristic_weight: 0.25\ncount: 3\npresets: [p.yml]\n")
    monkeypatch.setattr(sys, "argv", ["x", "--config", "cmp.yml"])
    (name, cfg), = cm.build_configs(cm.parse_args())
    assert name == "p" and cfg.count == 3 and cfg.heuristic_weight == 0.25

# ---------- tools
def test_softmax_underflow_and_distribution():
    from utils.sampling import softmax_choice
    assert softmax_choice([-5000.0, -5001.0]) in (0, 1)         # used to ZeroDivisionError
    rng = random.Random(1); n = 20000
    c = collections.Counter(softmax_choice([0.0, math.log(3)], rng=rng) for _ in range(n))
    assert abs(c[1] / n - 0.75) < 0.02

def test_result_writer():
    from utils.result_writer import writeline
    writeline("ignored\n", "")                                   # used to raise UnboundLocalError
    writeline("a\n", "d/x"); writeline("b\n", "d/x")
    assert open("result/d/x.csv").read() == "a\nb\n"                # visible without closing (line-buffered)
    from utils import result_writer
    handle = result_writer._handles[os.path.abspath("result/d/x.csv")]
    writeline("c\n", "d/x")
    assert result_writer._handles[os.path.abspath("result/d/x.csv")] is handle   # one open handle per file
    result_writer.close_all(); writeline("d\n", "d/x")                           # reopened in append mode
    assert open("result/d/x.csv").read() == "a\nb\nc\nd\n"

def test_checkpoint_name_keeps_protein_and_date():
    from search.checkpoint import SearchCheckpointMixin
    class T(SearchCheckpointMixin):
        _checkpoint_suffix = "t"
    from settings.config import Config
    T.config = Config()
    a, b = T(), T(); a._init_checkpoint_state(); b._init_checkpoint_state(); a.job_name = "ar_20261202/l4_r1_nmcs"; b.job_name = "her2_20261202/l4_r1_nmcs"
    assert os.path.basename(a.checkpoint_path) == "ar_20261202_l4_r1_nmcs_t.pkl"
    assert a.checkpoint_path != b.checkpoint_path

# ---------- run_search
def _argv(monkeypatch, yaml_text=""):
    """Run main() with a config file of the given extra lines (level 1, protein ar)."""
    open("run.yml", "w").write("level: 1\nprotein: ar\n" + yaml_text)
    monkeypatch.setattr(sys, "argv", ["dsmc", "--config", "run.yml"])

def test_abort_after_consecutive_failures(monkeypatch):
    import main.run_search as rs
    calls = []
    monkeypatch.setattr(rs, "run_molecule", lambda *a, **k: calls.append(1) or None)
    _argv(monkeypatch)
    with pytest.raises(SystemExit) as e: rs.main()
    assert e.value.code == 1 and len(calls) == 50                   # the default max_consecutive_failures
    calls.clear(); _argv(monkeypatch, "max_consecutive_failures: 3\n")
    with pytest.raises(SystemExit): rs.main()
    assert len(calls) == 3

def test_targets_reach_state_and_bins_overflow(monkeypatch):
    import main.run_search as rs
    seen = []
    def fake(config, st, job, o_to_c_target=None, n_to_c_target=None, cache=None):
        seen.append((o_to_c_target, n_to_c_target)); return None
    monkeypatch.setattr(rs, "run_molecule", fake)
    _argv(monkeypatch, "max_consecutive_failures: 2\n")
    with pytest.raises(SystemExit): rs.main()
    assert seen and all(o >= 0.0 and n >= 0.0 for o, n in seen)   # targets reach the run (was -1.0 / off before)
    bins = [0.0] * 20; rs.update_bins(bins, 0.04); rs.update_bins(bins, 1.7); rs.update_bins(bins, 1.0)
    assert bins[0] == 1 and bins[19] == 2                        # >=1.0 used to be dropped

def test_resume_next_day_reuses_job(monkeypatch):
    import main.run_search as rs
    jobs = []
    class Boom(Exception): pass
    def fake(config, st, job, **kw):
        jobs.append(job)
        if len(jobs) == 3: raise Boom()                            # "killed" during molecule 3
        return ("CC", 1.0, -7.0, 1.0, 2, 0, 0)
    monkeypatch.setattr(rs, "run_molecule", fake)
    _argv(monkeypatch, "checkpoint: true\ncount: 4\n")
    real = time.strftime
    monkeypatch.setattr(rs.time, "strftime", lambda f, *a: "20261201" if f == "%Y%m%d" else real(f, *a))
    with pytest.raises(Boom): rs.main()
    assert os.path.exists("checkpoint/ar_l1_r1_nmcs.job")
    monkeypatch.setattr(rs.time, "strftime", lambda f, *a: "20261202" if f == "%Y%m%d" else real(f, *a))  # next day
    rs.main()
    assert set(jobs) == {"ar_20261201/l1_r1_nmcs"}, jobs                # stayed on the original job name
    assert len(jobs) == 3 + 2                                      # 2 done before kill, resumed at 2 -> 2 more
    assert not os.path.exists("checkpoint/ar_l1_r1_nmcs.job")   # pointer removed on completion

def test_no_checkpoint_means_fresh_name(monkeypatch):
    import main.run_search as rs
    from settings.config import Config
    name, ptr = rs.resolve_job_name(Config(level=1), False)
    assert ptr is None and name.startswith("ar_") and not os.path.exists("checkpoint")

# ---------- methods
def test_lazy_progress_fires_and_no_wasted_scoring(monkeypatch):
    """Lazy NMCS used to never log progress (best_yet started at 0.0) and scored the start state."""
    from settings.config import Config
    from search.base import make_search, playout
    from game import smiles_gen as G
    from scoring import registry
    import helpers
    class LengthScorer(helpers.FakeSynthScorer):
        def score(self, st): return 1.0 / (1 + len(st.seq))        # utility -1/(1+len)
    st = playout(G.State.new(), 0.0)
    assert st.terminal()                                           # a plain playout takes no scorer at all
    scorer = helpers.CountingScorer(LengthScorer())
    monkeypatch.setitem(registry._FACTORIES, "aizynthfinder", lambda ctx: scorer)
    cfg = Config(level=1, level_scorers={1: "aizynthfinder"}, prune_ratio=0.5, tie_break="lipinski",
                       result="frame-best", heuristic_weight=0.0)
    make_search(cfg, registry.ScorerContext(protein="ar"), "lz_test").run(G.State.new())
    assert scorer.calls > 0
    assert os.path.exists("result/lz_test_progress.csv") and open("result/lz_test_progress.csv").read().strip()

def test_nmcs_pool_is_reused_across_molecules(monkeypatch):
    import search.nmcs as N
    from search import pool
    from settings.config import Config
    from search.base import make_search
    from game import smiles_gen as G
    from scoring.registry import ScorerContext
    monkeypatch.setattr("settings.config.cpu_count", lambda: 2)
    cfg = Config(level=1, level_scorers={1: "aizynthfinder"}, heuristic_weight=0.0)
    pids = []
    for i in range(2):
        st = make_search(cfg, ScorerContext(protein="ar"), "pool_test").run(G.State.new())
        assert st is not None
        pids.append(sorted(p.pid for p in pool._pool._pool))
    assert pids[0] == pids[1] and len(pids[0]) == 2               # same worker processes both times
    import signal
    assert pool._pool.apply(signal.getsignal, (signal.SIGUSR1,)) == signal.SIG_IGN
    pool.close_pool(); assert pool._pool is None
