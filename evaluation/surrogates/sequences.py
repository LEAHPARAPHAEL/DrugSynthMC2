"""Protein sequences of the docked receptors, read from the receptor files (PDB / PDBQT).

BALM takes the target as an amino-acid sequence. The most faithful input is the sequence of the construct that
is docked (the receptor file of `vina.receptor_files`), residue names of the C-alpha atoms in file order.
(HER2's PDBQT has no original numbering, so gaps cannot be seen: a gap would only shorten the sequence.)
"""

import json
import os
import sys

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "ASH": "D", "GLH": "E", "LYN": "K",
}

RECEPTORS = {
    "ar": "data/proteins/ar/ar_structures/ar_ap.pdbqt",
    "her2": "data/proteins/her2/her2_structures/her2_kd.pdbqt",
}


def sequence_of(path: str) -> str:
    residues, seen = [], set()
    with open(path) as handle:
        for line in handle:
            if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA":
                key = (line[21], line[22:27])
                if key not in seen:
                    seen.add(key)
                    residues.append(THREE_TO_ONE.get(line[17:20].strip(), "X"))
    return "".join(residues)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    out = {name: sequence_of(os.path.join(root, path)) for name, path in RECEPTORS.items()}
    json.dump(out, sys.stdout, indent=1)
