"""The labelled buffer: every molecule that was labelled by an oracle, with all its raw oracle columns.

One append-only JSONL file (`<dir>/labels.jsonl`), one line per write: `{"smiles", "round", "source", "values":
{column: number}, "meta": {...}}`. SMILES are stored in RDKit canonical form so the same molecule is never twice in
the buffer. A later line for a known molecule MERGES into the earlier one (new columns are added, an existing column is
overwritten: relabelling by a better oracle), so a second oracle (e.g. Boltz-2) adds its column to the same row.
One writer at a time (the labelling stage); readers may open it any time (a torn last line is skipped).
"""

import csv
import json
import os

import numpy as np

from utils.smiles_utils import parse_smiles


def canonical(smiles):
    """RDKit canonical SMILES, or None when RDKit rejects it."""
    from rdkit import Chem

    mol = parse_smiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


class Buffer:
    def __init__(self, directory):
        self.dir = directory
        self.path = os.path.join(directory, "labels.jsonl")
        self._rows = {}                      # canonical SMILES -> row
        self._handle = None
        self._load()

    def _load(self):
        if not os.path.isfile(self.path):
            return
        with open(self.path, "rb") as f:
            data = f.read()
        for line in data[:data.rfind(b"\n") + 1].splitlines():     # complete lines only
            try:
                self._merge(json.loads(line))
            except (ValueError, KeyError, TypeError):
                continue                      # damaged line: skip

    def _merge(self, record):
        row = self._rows.setdefault(record["smiles"], {
            "smiles": record["smiles"], "round": record.get("round", 0), "source": record.get("source", ""),
            "values": {}, "meta": {}})
        row["values"].update(record.get("values", {}))
        row["meta"].update(record.get("meta", {}))

    def add(self, smiles, values, round=0, source="", meta=None):
        """Add / merge one labelled molecule; returns False (nothing written) for an invalid SMILES or no finite value."""
        smi = canonical(smiles)
        values = {k: float(v) for k, v in values.items() if v is not None and np.isfinite(v)}
        if smi is None or not values:
            return False
        record = {"smiles": smi, "round": int(round), "source": source, "values": values, "meta": meta or {}}
        os.makedirs(self.dir, exist_ok=True)
        if self._handle is None:
            self._handle = open(self.path, "a", buffering=1)
        self._handle.write(json.dumps(record) + "\n")
        self._merge(record)
        return True

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __len__(self):
        return len(self._rows)

    def __contains__(self, smiles):
        return canonical(smiles) in self._rows

    def has(self, smiles, column):
        """True when the molecule is in the buffer with a value for `column`."""
        row = self._rows.get(canonical(smiles))
        return row is not None and column in row["values"]

    def rows(self):
        return list(self._rows.values())

    def row(self, smiles):
        """The row of a molecule (canonical or not), or None."""
        return self._rows.get(canonical(smiles))

    def table(self, column):
        """(smiles list, values array, rounds array) of the molecules that have `column`."""
        rows = [r for r in self._rows.values() if column in r["values"]]
        return ([r["smiles"] for r in rows], np.array([r["values"][column] for r in rows]),
                np.array([r["round"] for r in rows]))

    def import_csv(self, path, smiles_column, value_column, column, source="file"):
        """Add the rows of a CSV file (one value column) under `column`; returns how many rows were new or changed."""
        added = 0
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for name in (smiles_column, value_column):
                if name not in (reader.fieldnames or []):
                    raise ValueError(f"column {name!r} not in {path} (columns: {reader.fieldnames})")
            for row in reader:
                try:
                    value = float(row[value_column])
                except ValueError:
                    continue
                smi = canonical(row[smiles_column])
                if smi is None or self._rows.get(smi, {}).get("values", {}).get(column) == value:
                    continue
                added += self.add(smi, {column: value}, round=0, source=source)
        return added
