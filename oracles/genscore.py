"""Client of the GenScore worker: one long-lived subprocess (own Python environment), restarted when it dies."""

import os

from oracles.base import OracleError
from oracles.worker import WorkerClient

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "genscore_worker.py")


class GenscoreClient(WorkerClient):
    def __init__(self, command, timeout):
        super().__init__(command, timeout, name="GenScore")

    @classmethod
    def from_settings(cls, settings, timeout):
        """`settings`: OracleConfig.genscore; `timeout`: OracleConfig.timeout."""
        python, repo = os.path.expanduser(settings.python), os.path.expanduser(settings.repo)
        for what, path in (("GenScore interpreter (oracle.genscore.python)", python),
                           ("GenScore repository (oracle.genscore.repo)", repo)):
            if not os.path.exists(path):
                raise OracleError(f"{what} not found: {path}")
        return cls([python, WORKER, "--repo", repo], timeout)

    def score(self, pocket, ligands, models, cutoff):
        """{model: {molecule name: score}} for every molecule of the SDF `ligands`."""
        request = {"pocket": os.path.abspath(pocket), "ligands": os.path.abspath(ligands), "models": list(models), "cutoff": cutoff}
        return self.call(request)["scores"]
