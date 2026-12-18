"""AskcosScorer against a fake ASKCOS server (a local HTTP server in a thread):
request shape, solved / unsolved / failure scores, cache key, registry, CLI, a search."""

import json
import pickle
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from settings.config import Config
from scoring.base import FAILED_SYNTHESIS_SCORE, WORKER
from search.base import make_search
from game import smiles_gen as G
from scoring import registry
from scoring.askcos import MCTS_PATH, AskcosScorer
from scoring.cache import ScoreCache


def state_of(tokens):
    st = G.State.new()
    st.tokens = list(tokens)
    return st


class Fake:
    """Behaviour of the fake server, changed per test."""

    def __init__(self):
        self.requests = []          # (path, parsed body)
        self.mode = "normal"        # normal | http500 | garbage | missing
        self.solved = lambda smiles: "N" in smiles   # molecules with a nitrogen "have a route"


@pytest.fixture
def server():
    fake = Fake()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append((self.path, body))
            if fake.mode == "http500":
                self.send_response(500)
                self.end_headers()
                return
            if fake.mode == "garbage":
                payload = b"<html>not json</html>"
            elif fake.mode == "missing":
                payload = json.dumps({"result": {"stats": {}}}).encode()
            else:
                paths = 3 if fake.solved(body["smiles"]) else 0
                payload = json.dumps({"result": {"stats": {"total_paths": paths, "first_path_time": 0.2}}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield fake
    httpd.shutdown()
    httpd.server_close()


def test_solved_and_unsolved(server):
    scorer = AskcosScorer(url=server.url)
    assert scorer.score(state_of("CCN")) == 0.0       # pathway found
    assert scorer.score(state_of("CCO")) == 1.0       # none found
    assert not scorer.is_failure(0.0) and not scorer.is_failure(1.0)
    assert scorer.utility(0.0) > scorer.utility(1.0)  # lower raw = better


def test_request_follows_the_example_script(server):
    AskcosScorer(url=server.url + "/", expansion_time=3, max_depth=4, max_iterations=77,
                 retro_model="uspto").score(state_of("CCN"))
    path, body = server.requests[0]
    assert path == MCTS_PATH == "/api/tree-search/mcts/call-sync-without-token"
    assert body["smiles"] == "CCN"
    assert body["build_tree_options"]["expansion_time"] == 3
    assert body["build_tree_options"]["max_depth"] == 4
    assert body["build_tree_options"]["max_iterations"] == 77
    assert body["build_tree_options"]["return_first"] is True
    backend = body["expand_one_options"]["retro_backend_options"][0]
    assert backend["retro_backend"] == "template_relevance" and backend["retro_model_name"] == "uspto"
    assert "enumerate_paths_options" in body


@pytest.mark.parametrize("mode", ["http500", "garbage", "missing"])
def test_bad_answers_are_failures(server, mode):
    server.mode = mode
    scorer = AskcosScorer(url=server.url)
    raw = scorer.score(state_of("CCN"))
    assert raw == FAILED_SYNTHESIS_SCORE and scorer.is_failure(raw)


def test_unreachable_server_is_a_failure():
    assert AskcosScorer(url="http://127.0.0.1:1").score(state_of("CCN")) == FAILED_SYNTHESIS_SCORE


def test_cache_key_covers_the_settings_and_failures_are_not_cached(server):
    a = AskcosScorer(url=server.url, expansion_time=5)
    assert a.cache_key_params() != AskcosScorer(url=server.url, expansion_time=9).cache_key_params()
    assert a.cache_key_params() != AskcosScorer(url=server.url, retro_model="x").cache_key_params()
    cache = ScoreCache()
    st = state_of("CCN")
    server.mode = "http500"
    assert cache.score(a, st) == FAILED_SYNTHESIS_SCORE
    server.mode = "normal"
    assert cache.score(a, st) == 0.0                  # retried, not poisoned
    n = len(server.requests)
    assert cache.score(a, st) == 0.0 and len(server.requests) == n   # now cached


def test_flags_and_pickling():
    s = AskcosScorer(url="http://x:1")
    assert s.kind == WORKER and not s.maximize
    assert pickle.loads(pickle.dumps(s)).cache_key_params() == s.cache_key_params()


def test_registry_and_config_accept_askcos():
    assert "askcos" in registry.SCORER_NAMES
    assert isinstance(registry.make_scorer("askcos"), AskcosScorer)
    cfg = Config(level=2, level_scorers={1: "askcos", 2: "lipinski"})
    assert cfg.resolved_level_scorers() == ["askcos", "lipinski"]
    assert Config(algorithm="nrpa", scorer="askcos").scorer == "askcos"


def test_search_with_askcos_level_one(server, monkeypatch):
    monkeypatch.setitem(registry._FACTORIES, "askcos", lambda ctx: AskcosScorer(url=server.url, expansion_time=1))
    cfg = Config(level=1, level_scorers={1: "askcos"}, width=3, heuristic_weight=0.0,
                       tie_break="lipinski", result="frame-best")
    random.seed(3)
    out = make_search(cfg, registry.ScorerContext(protein="ar"), "ak", ScoreCache()).run(G.State.new())
    assert out.terminal()
    assert len(server.requests) > 0 and all(p == MCTS_PATH for p, _ in server.requests)
