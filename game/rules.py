"""Fixed vocabulary and chemistry of the molecule-building game (not tunable: the
tunable rules, such as ring sizes and the n-gram settings, are `Config.game`).

Atom letters are the State token vocabulary: `U` = S(=O)(=O), `M` = S(=O), `L` = Cl,
`W` = C(F)(F)(F); digits are ring labels.
"""

from typing import Tuple

ATOMS = ['C', 'O', 'N', 'F', 'S', 'P', 'U', 'M', 'L', 'W']
NUMBERS = ['1', '2', '3', '4', '5', '6', '7', '8', '9']

# Per-atom covalence used by play() when adding an atom.
ATOM_COVALENCE = {
    'C': 3, 'N': 2, 'O': 1, 'F': 0, 'S': 1, 'U': 1, 'M': 1, 'L': 0, 'W': 0,
}

LEGAL_BONDS: frozenset[Tuple[str, str, int]] = frozenset({
    ('C', 'C', 1),
    ('C', 'O', 1),
    ('C', 'N', 1),
    ('C', 'F', 1),
    ('C', 'S', 1),
    ('C', 'P', 1),
    ('C', 'B', 1),
    ('O', 'B', 1),
    ('C', 'c', 1),
    ('C', 'I', 1),
    ('O', 'N', 1),
    ('N', 'N', 1),
    ('N', 'S', 1),
    ('N', 'P', 1),
    ('P', 'S', 1),
    ('C', 'C', 2),
    ('C', 'O', 2),
    ('C', 'N', 2),
    ('C', 'S', 2),
    ('O', 'N', 2),
    ('O', 'S', 2),
    ('N', 'N', 2),
    ('N', 'P', 2),
    ('S', 'P', 2),
    ('C', 'N', 3),
    ('C', 'C', 3)
})
