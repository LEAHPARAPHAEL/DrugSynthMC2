"""Standardization of the reference molecule sets (drugs) the move generator and its n-gram
tables are derived from.

    python -m preprocessing.standardize [--config FILE]

Reads the CSV files named in the config (`sources`), brings every molecule to one canonical
form and writes ONE deduplicated file (`output`), plus a file of the rejected molecules with the
reason (`rejected`). The form is what the game of `game/` can express:

  1. the largest fragment (salts, solvents, counter-ions go);
  2. only the allowed elements (`allowed_elements`);
  3. acids and bases neutralized (charge-separated sulfoxides written as S=O); the charged groups of `allowed_charged_groups` (nitro,
     N-oxide) stay, any other formal charge rejects the molecule;
  4. no stereochemistry, no isotopes, no radicals;
  5. size window (`min_heavy_atoms`, `max_mol_weight`);
  6. Kekule SMILES (no aromatic atoms), canonical atom order.

Duplicates are merged on the connectivity block of the InChIKey (it also merges tautomers
written differently); the merged row lists every source and id it came from.
"""

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field, fields
from typing import Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from settings.config import find_config, read_yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/standardize.yml"
OUTPUT_COLUMNS = ["smiles", "inchikey14", "heavy_atoms", "mol_weight", "phase", "sources", "ids", "name"]


@dataclass
class Source:
    """One input CSV file."""
    path: str
    label: str                          # short name of the source, kept in the output
    smiles_column: str
    delimiter: str = ","
    id_column: Optional[str] = None
    name_column: Optional[str] = None
    phase_column: Optional[str] = None  # clinical phase (ChEMBL: 4 = approved); negative = unknown
    where: dict = field(default_factory=dict)   # column -> list of accepted values (rows elsewhere are skipped)


def _default_sources():
    return [
        Source(path="data/drugs/chembl_drugs.csv", label="chembl", delimiter=";", smiles_column="Smiles",
               id_column="Parent Molecule", name_column="Name", phase_column="Phase",
               where={"Drug Type": ["1:Synthetic Small Molecule"]}),
        Source(path="data/drugs/proteiniq_drugs.csv", label="proteiniq", smiles_column="SMILES",
               id_column="ChEMBL ID", name_column="Name"),
    ]


@dataclass
class StandardizeConfig:
    sources: list = field(default_factory=_default_sources)
    allowed_elements: list = field(default_factory=lambda: ["C", "N", "O", "S", "F", "Cl"])
    # SMARTS of the charged groups that are kept; the atoms they match may carry their charge.
    allowed_charged_groups: dict = field(default_factory=lambda: {
        "nitro": "[N+](=O)[O-]",
        "n_oxide": "[#7+][O-]",
    })
    max_mol_weight: float = 800.0
    min_heavy_atoms: int = 5
    output: str = "data/drugs/standardized.csv"
    rejected: str = "data/drugs/rejected.csv"

    def __post_init__(self):
        self.sources = [s if isinstance(s, Source) else _make_source(s) for s in self.sources]
        if not self.sources:
            raise ValueError("`sources` is empty")
        labels = [s.label for s in self.sources]
        if len(set(labels)) != len(labels):
            raise ValueError(f"source labels must be unique: {labels}")
        if not self.allowed_elements:
            raise ValueError("`allowed_elements` is empty")
        if self.min_heavy_atoms < 1 or self.max_mol_weight <= 0:
            raise ValueError("`min_heavy_atoms` must be >= 1 and `max_mol_weight` > 0")
        for name, smarts in self.allowed_charged_groups.items():
            if Chem.MolFromSmarts(smarts) is None:
                raise ValueError(f"allowed_charged_groups[{name!r}]: invalid SMARTS {smarts!r}")

    @classmethod
    def from_dict(cls, data: dict) -> "StandardizeConfig":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown key(s) {unknown} in the standardize config (valid: {sorted(known)})")
        return cls(**data)

    @classmethod
    def from_yaml(cls, name) -> "StandardizeConfig":
        return cls.from_dict(read_yaml(find_config(name)))


def _make_source(data: dict) -> Source:
    known = {f.name for f in fields(Source)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown key(s) {unknown} in a source (valid: {sorted(known)})")
    return Source(**data)


@dataclass
class Standardized:
    smiles: str          # Kekule, canonical, no stereo
    key: str             # connectivity block of the InChIKey (canonical SMILES if InChI is unavailable)
    heavy_atoms: int
    mol_weight: float


_UNCHARGER = rdMolStandardize.Uncharger()


def _largest_fragment(mol):
    fragments = Chem.GetMolFrags(mol, asMols=True)
    return max(fragments, key=lambda f: (f.GetNumHeavyAtoms(), Descriptors.MolWt(f)))


def _connectivity_key(mol) -> str:
    key = Chem.MolToInchiKey(mol)
    return key.split("-")[0] if key else Chem.MolToSmiles(mol)


def standardize_smiles(smiles, config: StandardizeConfig, _charged_patterns=None):
    """(Standardized, None) or (None, reason). Reasons: empty-smiles, unparsable, element:<X>,
    charged, radical, too-small, too-heavy, kekule-roundtrip."""
    smiles = (smiles or "").strip()
    if not smiles:
        return None, "empty-smiles"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None, "unparsable"
    mol = _largest_fragment(mol)

    allowed = set(config.allowed_elements)
    for symbol in sorted({atom.GetSymbol() for atom in mol.GetAtoms()} - allowed):
        return None, f"element:{symbol}"

    mol = _neutralize_sulfoxides(_UNCHARGER.uncharge(mol))
    patterns = _charged_patterns if _charged_patterns is not None else compile_charged_groups(config)
    keep_charge = {i for pattern in patterns for match in mol.GetSubstructMatches(pattern) for i in match}
    if any(a.GetFormalCharge() != 0 and a.GetIdx() not in keep_charge for a in mol.GetAtoms()):
        return None, "charged"
    if any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
        return None, "radical"

    for atom in mol.GetAtoms():
        atom.SetIsotope(0)
    Chem.RemoveStereochemistry(mol)
    Chem.SanitizeMol(mol)

    heavy = mol.GetNumHeavyAtoms()
    weight = Descriptors.MolWt(mol)
    if heavy < config.min_heavy_atoms:
        return None, "too-small"
    if weight > config.max_mol_weight:
        return None, "too-heavy"

    key = _connectivity_key(mol)
    kekule = Chem.Mol(mol)
    Chem.Kekulize(kekule, clearAromaticFlags=True)
    out = Chem.MolToSmiles(kekule, kekuleSmiles=True)
    back = Chem.MolFromSmiles(out)
    if back is None or _connectivity_key(back) != key:
        return None, "kekule-roundtrip"
    return Standardized(out, key, heavy, round(weight, 3)), None


_CHARGE_SEPARATED_SULFOXIDE = Chem.MolFromSmarts("[#16+;X3:1][O-;X1:2]")


def _neutralize_sulfoxides(mol):
    """Some sources write a sulfoxide charge-separated, C[S+]([O-])C; it is the neutral C[S](=O)C."""
    matches = mol.GetSubstructMatches(_CHARGE_SEPARATED_SULFOXIDE)
    if not matches:
        return mol
    editable = Chem.RWMol(mol)
    for sulfur, oxygen in matches:
        editable.GetAtomWithIdx(sulfur).SetFormalCharge(0)
        editable.GetAtomWithIdx(oxygen).SetFormalCharge(0)
        editable.GetBondBetweenAtoms(sulfur, oxygen).SetBondType(Chem.BondType.DOUBLE)
    Chem.SanitizeMol(editable)
    return editable.GetMol()


def compile_charged_groups(config: StandardizeConfig):
    return [Chem.MolFromSmarts(s) for s in config.allowed_charged_groups.values()]


def _phase(text):
    """Clinical phase as a number; None when absent or unknown (ChEMBL writes -1)."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _format_phase(value):
    if value is None:
        return ""
    return str(int(value)) if value == int(value) else str(value)


def read_source(source: Source):
    """Rows of one source as dicts with id / name / phase / smiles; rows excluded by `where`
    are counted but not returned."""
    csv.field_size_limit(sys.maxsize)
    rows, skipped = [], 0
    with open(source.path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=source.delimiter)
        needed = [source.smiles_column, *source.where]
        missing = [c for c in needed if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{source.path}: column(s) {missing} not found (columns: {reader.fieldnames})")
        for row in reader:
            if any(row[c] not in accepted for c, accepted in source.where.items()):
                skipped += 1
                continue
            rows.append({
                "id": (row.get(source.id_column) or "").strip() if source.id_column else "",
                "name": (row.get(source.name_column) or "").strip() if source.name_column else "",
                "phase": _phase(row.get(source.phase_column)) if source.phase_column else None,
                "smiles": row[source.smiles_column],
            })
    return rows, skipped


def run(config: StandardizeConfig) -> dict:
    """Standardize every source, write the output and the rejects, return the statistics."""
    RDLogger.DisableLog("rdApp.*")
    patterns = compile_charged_groups(config)
    merged = {}                                   # key -> entry, in order of first appearance
    stats = {}
    rejects = []
    for source in config.sources:
        rows, skipped = read_source(source)
        counts = Counter()
        for row in rows:
            result, reason = standardize_smiles(row["smiles"], config, patterns)
            if result is None:
                counts[reason] += 1
                rejects.append((source.label, row["id"], row["name"], reason, row["smiles"]))
                continue
            counts["accepted"] += 1
            entry = merged.get(result.key)
            if entry is None:
                entry = merged[result.key] = {"std": result, "sources": [], "ids": [], "name": "", "phase": None}
            else:
                counts["duplicate-of-earlier"] += 1
            if source.label not in entry["sources"]:
                entry["sources"].append(source.label)
            if row["id"] and row["id"] not in entry["ids"]:
                entry["ids"].append(row["id"])
            entry["name"] = entry["name"] or row["name"]
            if row["phase"] is not None:
                entry["phase"] = row["phase"] if entry["phase"] is None else max(entry["phase"], row["phase"])
        stats[source.label] = {"rows": len(rows), "skipped_by_where": skipped, **counts}

    with open(config.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(OUTPUT_COLUMNS)
        for entry in merged.values():
            std = entry["std"]
            writer.writerow([std.smiles, std.key, std.heavy_atoms, std.mol_weight, _format_phase(entry["phase"]),
                             ";".join(entry["sources"]), ";".join(entry["ids"]), entry["name"]])
    with open(config.rejected, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "id", "name", "reason", "input_smiles"])
        writer.writerows(rejects)

    overlap = Counter(";".join(e["sources"]) for e in merged.values())
    phases = Counter(_format_phase(e["phase"]) or "unknown" for e in merged.values())
    return {"sources": stats, "unique_molecules": len(merged), "by_source_combination": dict(overlap),
            "by_phase": dict(phases)}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Standardize the reference drug sets (see configs/standardize.yml for every key).")
    parser.add_argument("--config", default=None, metavar="FILE",
                        help=f"YAML config file (a path, or a file name of configs/); default: the built-in "
                             f"defaults, which equal {DEFAULT_CONFIG}")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = StandardizeConfig.from_yaml(args.config) if args.config else StandardizeConfig()
    summary = run(config)
    logger.info("standardization summary:\n%s", json.dumps(summary, indent=2))
    logger.info("wrote %s (%d molecules) and %s", config.output, summary["unique_molecules"], config.rejected)


if __name__ == "__main__":
    main()
