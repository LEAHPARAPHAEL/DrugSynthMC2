"""Client of a long-lived worker subprocess that speaks JSON lines (one request line, one answer line), restarted when it dies.

Used for tools that live in their own Python environment and are slow to start (GenScore, Boltz-2): the worker keeps its
models loaded across requests. The worker side is a standalone script (no project imports, see `genscore_worker.py`):
its answer is `{"ok": true, ...}` or `{"ok": false, "error": "..."}`.
"""

import json
import subprocess
import tempfile
import threading

from oracles.base import OracleError


class WorkerError(OracleError):
    """The worker died, hung (`timed_out`) or answered with an error."""

    def __init__(self, message, timed_out=False):
        super().__init__(message)
        self.timed_out = timed_out


class WorkerClient:
    def __init__(self, command, timeout, name="worker", restart_on_error=False):
        """`restart_on_error`: also kill the worker after an error answer (its state may be broken, e.g. after an out of memory)."""
        self.command, self.timeout, self.name, self.restart_on_error = list(command), timeout, name, restart_on_error
        self.process = None
        self.log = None

    def _start(self):
        self.log = tempfile.TemporaryFile("w+")
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True)

    def _tail(self):
        if self.log is None:
            return ""
        self.log.flush()
        self.log.seek(0)
        return self.log.read()[-400:]

    def call(self, request):
        """The answer of the worker (a dict with `ok` true) to `request`; the worker is started on demand."""
        if self.process is None or self.process.poll() is not None:
            self._start()
        expired = threading.Event()
        timer = threading.Timer(self.timeout, lambda: (expired.set(), self.process.kill()))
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
            raise WorkerError(f"{self.name} worker died or timed out ({self.timeout:.0f} s): {tail}", timed_out=expired.is_set())
        response = json.loads(line)
        if not response["ok"]:
            if self.restart_on_error:
                self.close()
            raise WorkerError(f"{self.name} failed: {response['error']}")
        return response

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
