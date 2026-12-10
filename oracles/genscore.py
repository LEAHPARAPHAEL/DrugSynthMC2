"""Client of the GenScore worker: one long-lived subprocess (own Python environment), restarted when it dies."""

import json
import os
import subprocess
import tempfile
import threading

from oracles.base import OracleError

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "genscore_worker.py")


class GenscoreClient:
    def __init__(self, command, timeout):
        self.command, self.timeout = list(command), timeout
        self.process = None
        self.log = None

    @classmethod
    def from_settings(cls, settings, timeout):
        """`settings`: OracleConfig.genscore; `timeout`: OracleConfig.timeout."""
        python, repo = os.path.expanduser(settings.python), os.path.expanduser(settings.repo)
        for what, path in (("GenScore interpreter (oracle.genscore.python)", python),
                           ("GenScore repository (oracle.genscore.repo)", repo)):
            if not os.path.exists(path):
                raise OracleError(f"{what} not found: {path}")
        return cls([python, WORKER, "--repo", repo], timeout)

    def _start(self):
        self.log = tempfile.TemporaryFile("w+")
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True)

    def _tail(self):
        if self.log is None:
            return ""
        self.log.flush()
        self.log.seek(0)
        return self.log.read()[-400:]

    def score(self, pocket, ligands, models, cutoff):
        """{model: {molecule name: score}} for every molecule of the SDF `ligands`."""
        if self.process is None or self.process.poll() is not None:
            self._start()
        request = {"pocket": os.path.abspath(pocket), "ligands": os.path.abspath(ligands), "models": list(models), "cutoff": cutoff}
        timer = threading.Timer(self.timeout, self.process.kill)
        timer.start()
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except (BrokenPipeError, OSError):
            line = ""
        finally:
            timer.cancel()
        if not line:
            tail = self._tail()
            self.close()
            raise OracleError(f"GenScore worker died or timed out ({self.timeout:.0f} s): {tail}")
        response = json.loads(line)
        if not response["ok"]:
            raise OracleError(f"GenScore failed: {response['error']}")
        return response["scores"]

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=10)
            except Exception:
                self.process.kill()
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None
