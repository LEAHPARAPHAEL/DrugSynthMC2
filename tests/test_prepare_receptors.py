"""preprocessing.prepare_receptors: chain cleaning, ligand box, files written (obabel replaced by a copy)."""

import json
import os
import re

import pytest

from preprocessing import prepare_receptors as P


def line(serial, name, res, chain, number, xyz, element, record="ATOM", alt=" "):
    return (f"{record:<6s}{serial:5d} {name:<4s}{alt}{res:>3s} {chain}{number:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {element:>2s}")


def tiny_entry(extra=()):
    """Chain A: 130 residues x 4 atoms, chain B: 3 atoms, ligand LIG (chain A), water, a hydrogen, an alternate location."""
    rows, serial = [], 0
    for i in range(130):
        for name, element in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
            serial += 1
            rows.append(line(serial, name, "ALA", "A", 600 + i + (3 if i >= 100 else 0), (i * 3.8, 0.1 * serial % 7, 0), element))
    rows.append(line(900, "CB", "ALA", "A", 600, (1, 1, 1), "C", alt="B"))          # second location: dropped
    rows.append(line(901, "H", "ALA", "A", 600, (1, 2, 1), "H"))                     # hydrogen: dropped
    rows.append(line(902, "CA", "GLY", "B", 5, (50, 50, 50), "C"))                   # other chain: dropped
    for k, xyz in enumerate([(10.0, 2.0, 0.0), (12.0, 4.0, 1.0), (14.0, 3.0, 3.0)]):
        rows.append(line(950 + k, f"C{k + 1}", "LIG", "A", 1101, xyz, "C", record="HETATM"))
    rows.append(line(960, "O", "HOH", "A", 1201, (3, 3, 3), "O", record="HETATM"))
    rows.append("TITLE     A TINY TEST ENTRY")
    return rows + list(extra)


def test_protein_lines_keeps_one_chain_without_extras():
    kept = P.protein_lines(tiny_entry(), "A")
    assert len(kept) == 130 * 4
    assert all(x.startswith("ATOM") and x[21] == "A" and x[16] == " " for x in kept)
    assert not any(x[12:16].strip() == "H" for x in kept)


def test_selenomethionine_becomes_methionine():
    mse = [line(1, "N", "MSE", "A", 1, (0, 0, 0), "N", record="HETATM"), line(2, "SE", "MSE", "A", 1, (1, 1, 1), "SE", record="HETATM")]
    kept = P.protein_lines(mse, "A")
    assert [x[:6] for x in kept] == ["ATOM  ", "ATOM  "]
    assert {x[17:20] for x in kept} == {"MET"}
    assert kept[1][12:16].strip() == "SD" and kept[1][76:78].strip() == "S"


def test_methylthio_cysteine_becomes_cysteine_without_the_adduct():
    atoms = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C"), ("SG", "S"), ("SD", "S"), ("CE", "C")]
    sch = [line(i + 1, name, "SCH", "A", 7, (i, 0, 0), el, record="HETATM") for i, (name, el) in enumerate(atoms)]
    kept = P.protein_lines(sch, "A")
    assert [x[12:16].strip() for x in kept] == ["N", "CA", "C", "O", "CB", "SG"]
    assert {x[17:20] for x in kept} == {"CYS"} and all(x.startswith("ATOM") for x in kept)


def test_variants_are_separate_proteins_and_not_prepared_by_default():
    assert set(P.BASE_PROTEINS) == {"ar", "esr1", "her2"} and set(P.BASE_PROTEINS) < set(P.TARGETS)
    receptors = [t.receptor for t in P.TARGETS.values()]
    assert len(set(receptors)) == len(receptors)                    # no two proteins share a receptor file
    controls = {"egfr", "cdk6", "akt1", "parp1"}                    # proteins of the protein-swap test, not variants of a base protein
    assert controls < set(P.TARGETS)
    assert all(name.startswith(tuple(P.BASE_PROTEINS)) for name in set(P.TARGETS) - controls)


def test_ligand_coordinates_and_missing_ligand():
    assert P.ligand_coordinates(tiny_entry(), "A", "LIG") == [(10.0, 2.0, 0.0), (12.0, 4.0, 1.0), (14.0, 3.0, 3.0)]
    with pytest.raises(ValueError):
        P.ligand_coordinates(tiny_entry(), "B", "LIG")
    with pytest.raises(ValueError):
        P.ligand_coordinates(tiny_entry(), "A", "XYZ")


def test_box_is_the_bounding_box_plus_margin_with_a_minimum():
    small = P.box_from_ligand([(0, 0, 0), (4, 2, 1)])
    assert small["center"] == [2.0, 1.0, 0.5] and small["size"] == [15, 15, 15]          # extent + 10 < 15
    big = P.box_from_ligand([(0, 0, 0), (14.2, 3, 20.1)])
    assert big["size"] == [24.5, 15, 30.5]                                                  # extent + 10, up to 0.5
    assert big["exhaustiveness"] == P.EXHAUSTIVENESS


def test_box_text_is_a_vina_config():
    text = P.box_text(P.box_from_ligand([(0, 0, 0), (4, 2, 1)]))
    values = dict(re.findall(r"(\w+) = ([-\d.]+)", text))
    assert set(values) == {"center_x", "center_y", "center_z", "size_x", "size_y", "size_z", "exhaustiveness"}
    assert float(values["size_x"]) == 15 and float(values["exhaustiveness"]) == 32


def test_residue_gaps():
    kept = P.protein_lines(tiny_entry(), "A")
    assert P.residue_gaps(kept) == [(699, 703)]


def test_prepare_writes_receptor_box_backup_and_provenance(tmp_path, monkeypatch):
    source = tmp_path / "entry.pdb"
    source.write_text("\n".join(tiny_entry()) + "\n")
    monkeypatch.setattr(P, "to_pdbqt", lambda pdb, pdbqt: open(pdbqt, "w").write("converted " + os.path.basename(pdb)))
    proteins = tmp_path / "proteins"
    (proteins / "ar").mkdir(parents=True)
    (proteins / "ar" / "ar_box.txt").write_text("old box")
    target = P.Target("TINY", "A", "LIG", "ar_tiny", "ar_old", "test")
    provenance = P.prepare("ar", target, str(proteins), source=str(source))
    structures = proteins / "ar" / "ar_structures"
    assert (structures / "ar_tiny.pdbqt").read_text() == "converted ar_tiny.pdb"
    assert (structures / "ar_tiny.pdb").read_text().count("\n") == 130 * 4 + 1
    assert (proteins / "ar" / "ar_box_ar_old.txt").read_text() == "old box"                 # the previous box is kept
    assert "center_x = 12.0" in (proteins / "ar" / "ar_box.txt").read_text()
    stored = json.loads((structures / "ar_tiny.json").read_text())
    assert stored == json.loads(json.dumps(provenance))
    assert stored["gaps_after_residue"] == [[699, 703]] and stored["n_residues"] == 130
    # a second run does not overwrite the backup with our own box
    P.prepare("ar", target, str(proteins), source=str(source))
    assert (proteins / "ar" / "ar_box_ar_old.txt").read_text() == "old box"


def test_too_small_chain_is_refused(tmp_path):
    source = tmp_path / "entry.pdb"
    source.write_text("\n".join(tiny_entry()[:60] + [x for x in tiny_entry() if "HETATM" in x]) + "\n")
    with pytest.raises(ValueError):
        P.prepare("ar", P.Target("TINY", "A", "LIG", "ar_tiny", "ar_old"), str(tmp_path / "p"), source=str(source))


def test_the_default_receptors_are_the_prepared_ones():
    from settings.config import DEFAULT_RECEPTOR_FILES
    assert {p: f"{t.receptor}.pdbqt" for p, t in P.TARGETS.items()} == DEFAULT_RECEPTOR_FILES


@pytest.mark.parametrize("protein", sorted(P.TARGETS))
def test_installed_receptor_matches_its_provenance(protein):
    """The files in data/proteins (not part of a fresh checkout: skipped when absent) agree with the recipe."""
    root = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "proteins", protein)
    target = P.TARGETS[protein]
    path = os.path.join(root, f"{protein}_structures", f"{target.receptor}.json")
    if not os.path.exists(path):
        pytest.skip("receptor not prepared here")
    stored = json.load(open(path))
    assert (stored["pdb"], stored["chain"], stored["ligand_for_box"]) == (target.pdb, target.chain, target.ligand)
    box = open(os.path.join(root, f"{protein}_box.txt")).read()
    assert box == P.box_text(stored["box"])                      # the box file the search loads is the one of this receptor
    assert os.path.getsize(os.path.join(root, f"{protein}_structures", f"{target.receptor}.pdbqt")) > 100_000


def test_pocket_lines_keep_whole_residues_near_the_ligand():
    entry = tiny_entry()
    protein = P.protein_lines(entry, "A")
    ligand = P.ligand_coordinates(entry, "A", "LIG")
    pocket = P.pocket_lines(protein, ligand, cutoff=4.0)
    residues = {l[22:26] for l in pocket}
    assert residues and len(residues) < len({l[22:26] for l in protein})
    assert len(pocket) == 4 * len(residues)                                   # every atom of a kept residue
    assert pocket == [l for l in protein if l[22:26] in residues]             # file order kept
    assert P.pocket_lines(protein, ligand, cutoff=1000.0) == [l for l in protein if l.startswith("ATOM")]
