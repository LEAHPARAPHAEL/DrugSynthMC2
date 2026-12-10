"""The RDKit SA score as an oracle: exact, cheap, never learned (1 easy .. 10 hard, lower = better)."""

from oracles.base import Oracle
from scoring.sa import sa_value


class SaOracle(Oracle):
    name = "sa_score"
    columns = ("sa_score",)

    def label(self, smiles):
        with self.timed("sa_score"):
            values = [sa_value(s) for s in smiles]
        return [{"sa_score": v} if v is not None else {} for v in values]
