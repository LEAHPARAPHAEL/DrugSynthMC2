"""Boltz-2 worker: runs in the Boltz environment, talks JSON lines on stdin / stdout, keeps the models loaded between requests.

    <env-boltz python> oracles/boltz2_worker.py

Request:  {"args": [...]}  = the arguments of `boltz predict` (input folder first, then the flags).
Response: {"ok": true} or {"ok": false, "error": "..."}; the results are the files `boltz predict` writes.
The real `predict` command is run for every request (same code path as the command line); only the checkpoint loading is
memoized (`Boltz2.load_from_checkpoint`, keyed by its arguments), which is what costs the minutes of start-up of every call.
Standalone on purpose (no project imports). The boltz import happens inside `boltz_predictor`, so the protocol loop is
testable without it.
"""

import json
import os
import sys


def serve(run, stdin, stdout):
    """Answer one JSON request per line with `run(request)` until stdin closes."""
    for line in stdin:
        if not line.strip():
            continue
        try:
            run(json.loads(line))
            response = {"ok": True}
        except BaseException as error:             # click and lightning may raise SystemExit
            response = {"ok": False, "error": repr(error)[:500]}
        stdout.write(json.dumps(response) + "\n")
        stdout.flush()


def boltz_predictor():
    """The real request handler: `boltz predict` with the checkpoints loaded once."""
    from boltz.main import predict
    from boltz.model.models.boltz2 import Boltz2

    loaded, original = {}, Boltz2.load_from_checkpoint          # bound to the class

    def memoized(checkpoint, *args, **kwargs):
        key = (str(checkpoint), repr(sorted(kwargs.items(), key=lambda item: item[0])))
        if key not in loaded:
            loaded[key] = original(checkpoint, *args, **kwargs)
        return loaded[key]

    Boltz2.load_from_checkpoint = staticmethod(memoized)

    def run(request):
        predict.main(args=list(request["args"]), prog_name="boltz predict", standalone_mode=False)

    return run


def main():
    reply = os.fdopen(os.dup(1), "w")      # the protocol channel; library prints go to stderr
    os.dup2(2, 1)
    serve(boltz_predictor(), sys.stdin, reply)


if __name__ == "__main__":
    main()
