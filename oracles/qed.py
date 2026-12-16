"""RDKit QED as an oracle: exact, cheap, never learned (0 poor .. 1 drug-like, higher = better)."""

from oracles.base import Oracle
from scoring.qed import qed_value


class QedOracle(Oracle):
    name = "qed"
    columns = ("qed",)

    def label(self, smiles):
        with self.timed("qed"):
            values = [qed_value(s) for s in smiles]
        return [{"qed": v} if v is not None else {} for v in values]
