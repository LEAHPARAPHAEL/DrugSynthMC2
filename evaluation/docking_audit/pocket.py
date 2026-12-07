"""Which residues make the docked receptor's pocket different from the crystal structures?

    python -m evaluation.docking_audit.pocket

Superposes holo entries on `ar_ap.pdb` and reports (1) the pocket side-chain RMSD of every holo entry against `ar_ap` and
against the other holo entries (if the holo entries agree with each other and not with `ar_ap`, it is `ar_ap` that is
different), (2) per pocket residue the side-chain RMSD of `ar_ap` against the testosterone structure 2AM9, (3) the atoms of
`ar_ap` closer than 3.0 A to a crystal testosterone atom (clashes the ligand would have to push away).
"""

import numpy as np

from evaluation.docking_audit import redock as R
from evaluation.docking_audit import structures as S
from scoring import vina as V
from settings.config import Config, activate

BACKBONE = {"N", "CA", "C", "O"}


def sidechain_rmsd(a_atoms, b_atoms, residues, fit_b=None):
    """Side-chain heavy-atom RMSD over `residues` (numbers in the frame of `a`); b is first moved by `fit_b`."""
    sq = {}
    for n in residues:
        da = {x["name"]: x["xyz"] for x in a_atoms if x["num"] == n and not x["het"] and x["element"] != "H"}
        db = {x["name"]: (S.transform(x["xyz"], fit_b) if fit_b else x["xyz"]) for x in b_atoms
              if x["num"] - (fit_b["offset"] if fit_b else 0) == n and not x["het"] and x["element"] != "H"}
        sq[n] = [float(np.sum((da[k] - db[k]) ** 2)) for k in set(da) & set(db) if k not in BACKBONE]
    return sq


def rmsd(sq):
    values = [v for vs in sq.values() for v in vs]
    return float(np.sqrt(np.mean(values))) if values else float("nan")


def main():
    activate(Config())
    ap = S.read_atoms(V.receptor_path("ar").replace(".pdbqt", ".pdb"))
    names = {(a["num"]): a["res"] for a in ap if a["name"] == "CA"}
    holo = {}
    for code, resname in (("2AM9", "TES"), ("1E3G", "R18"), ("1T65", "DHT")):
        atoms = S.read_atoms(S.fetch(code))
        fit = S.superpose(atoms, ap)
        holo[code] = (atoms, fit, resname, S.pocket_residues(code, resname, fit))
    pocket = sorted(set().union(*[set(v[3]) for v in holo.values()]))
    print(f"pocket residues (within 4.5 A of a crystal steroid, ar_ap numbering): {len(pocket)}")
    print("\npocket side-chain RMSD (A), row entry against column entry:")
    entries = ["ar_ap"] + list(holo)
    print("| | " + " | ".join(entries) + " |\n|---|" + "---|" * len(entries))
    for a in entries:
        cells = []
        for b in entries:
            if a == b:
                cells.append("-")
                continue
            # express both in the ar_ap frame: ar_ap itself is the identity
            def moved(code):
                if code == "ar_ap":
                    return ap, None
                return holo[code][0], holo[code][1]
            atoms_a, fit_a = moved(a)
            atoms_b, fit_b = moved(b)
            sq = {}
            for n in pocket:
                da = {x["name"]: (S.transform(x["xyz"], fit_a) if fit_a else x["xyz"]) for x in atoms_a
                      if x["num"] - (fit_a["offset"] if fit_a else 0) == n and not x["het"] and x["element"] != "H"}
                db = {x["name"]: (S.transform(x["xyz"], fit_b) if fit_b else x["xyz"]) for x in atoms_b
                      if x["num"] - (fit_b["offset"] if fit_b else 0) == n and not x["het"] and x["element"] != "H"}
                sq[n] = [float(np.sum((da[k] - db[k]) ** 2)) for k in set(da) & set(db) if k not in BACKBONE]
            cells.append(f"{rmsd(sq):.2f}")
        print(f"| {a} | " + " | ".join(cells) + " |")

    atoms_2am9, fit, resname, _ = holo["2AM9"]
    print("\nper pocket residue, side-chain RMSD ar_ap vs 2AM9 (A), largest first:")
    per = []
    for n in pocket:
        da = {x["name"]: x["xyz"] for x in ap if x["num"] == n}
        db = {x["name"]: S.transform(x["xyz"], fit) for x in atoms_2am9 if x["num"] - fit["offset"] == n and not x["het"]}
        common = [k for k in set(da) & set(db) if k not in BACKBONE and not k.startswith("H")]
        if common:
            per.append((float(np.sqrt(np.mean([np.sum((da[k] - db[k]) ** 2) for k in common]))), n, names[n]))
    for value, n, res in sorted(per, reverse=True)[:10]:
        print(f"  {res}{n + fit['offset']}  {value:.2f}")

    tes = np.array([S.transform(x["xyz"], fit) for x in atoms_2am9 if x["het"] and x["res"] == resname and x["element"] != "H"])
    print("\nar_ap atoms closer than 3.0 A to a crystal testosterone atom:")
    close = []
    for x in ap:
        if x["element"] == "H":
            continue
        d = float(np.min(np.linalg.norm(tes - x["xyz"], axis=1)))
        if d < 3.0:
            close.append((d, f"{x['res']}{x['num'] + fit['offset']}:{x['name']}"))
    for d, label in sorted(close):
        print(f"  {label}  {d:.2f}")
    atoms_h = [x for x in atoms_2am9 if not x["het"] and x["element"] != "H"]
    close_holo = sum(float(np.min(np.linalg.norm(tes - S.transform(x["xyz"], fit), axis=1))) < 3.0 for x in atoms_h)
    print(f"  (the 2AM9 protein itself has {close_holo} heavy atoms closer than 3.0 A)")


if __name__ == "__main__":
    main()
