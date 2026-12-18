"""Fake Boltz-2 worker: the real protocol loop (`oracles.boltz2_worker.serve`); a request runs the fake `boltz` executable
(`FAKE_BOLTZ_*` variables apply) and a nonzero exit is an error answer. Every start is logged to FAKE_BIN_LOG as "boltz_worker".
FAKE_BOLTZ_WORKER=hang never answers, `die` exits without answering."""
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(here)))
sys.path.insert(0, here)
from fake_common import log_call  # noqa: E402
from oracles.boltz2_worker import serve  # noqa: E402


def run(request):
    mode = os.environ.get("FAKE_BOLTZ_WORKER", "ok")
    if mode == "die":
        os._exit(3)
    if mode == "hang":
        time.sleep(60)
    done = subprocess.run([sys.executable, os.path.join(here, "boltz"), "predict"] + request["args"], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr.strip() or f"exit {done.returncode}")


if __name__ == "__main__":
    log_call("boltz_worker")
    serve(run, sys.stdin, sys.stdout)
