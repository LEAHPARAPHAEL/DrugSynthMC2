"""Labelling stage: run every oracle on the molecules it has not labelled yet and merge its columns into the buffer."""

import logging

from learning.rewards import consensus_value
from settings.config import CONSENSUS_COLUMN

logger = logging.getLogger(__name__)


def label_molecules(oracles, buffer, smiles, round_number, origin, consensus=None):
    """Label `smiles` with each oracle (skipping the molecules whose first column is already in the buffer: a resumed
    round does not pay twice). `origin` = {smiles: {"slice": ..., ...}} is stored in each row's source / meta.
    `consensus` (`oracle.consensus`) adds the derived column `binding_consensus` to every molecule that has all its components.
    Returns {oracle name: {"labelled": n, "failed": m}}; a whole-batch failure raises OracleError."""
    stats = {}
    for oracle in oracles:
        pending = [s for s in smiles if not buffer.has(s, oracle.columns[0])]
        rows = oracle.label(pending) if pending else []
        done = failed = 0
        for s, row in zip(pending, rows):
            info = origin.get(s, {})
            if row and buffer.add(s, row, round=round_number, source=f"round{round_number}:{info.get('slice', '')}", meta=info):
                done += 1
            else:
                failed += 1
        stats[oracle.name] = {"labelled": done, "failed": failed}
        logger.info("%s: %d labelled, %d failed, %d already in the buffer", oracle.name, done, failed, len(smiles) - len(pending))
    if consensus is not None and consensus.used:
        made = 0
        for s in smiles:
            row = buffer.row(s)
            if row is None or CONSENSUS_COLUMN in row["values"]:
                continue
            value = consensus_value(row["values"], consensus.components, consensus.combine)
            if value is not None and buffer.add(s, {CONSENSUS_COLUMN: value}, round=round_number, source=row["source"]):
                made += 1
        logger.info("%s: %d derived", CONSENSUS_COLUMN, made)
    return stats
