"""Fake GenScore worker: the real protocol loop (`oracles.genscore_worker.serve`) with a made-up score function.

Score of a pose = model index + 0.01 x (the number before the underscore in its name). FAKE_GENSCORE_MODE: `error` answers
{"ok": false}, `die` exits without answering, `hang` never answers.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from oracles.genscore_worker import serve  # noqa: E402


def score(request):
    mode = os.environ.get("FAKE_GENSCORE_MODE", "ok")
    if mode == "error":
        raise RuntimeError("model exploded")
    if mode == "die":
        os._exit(3)
    if mode == "hang":
        time.sleep(60)
    names = []
    lines = open(request["ligands"]).read().split("\n")
    for k, line in enumerate(lines):
        if k == 0 or lines[k - 1] == "$$$$":
            if line.strip():
                names.append(line.strip())
    return {"scores": {m: {n: i + 0.01 * int(n.split("_")[0]) for n in names} for i, m in enumerate(request["models"])}}


if __name__ == "__main__":
    serve(score, sys.stdin, sys.stdout)
