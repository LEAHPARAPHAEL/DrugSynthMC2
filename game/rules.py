"""Fixed vocabulary and chemistry of the molecule-building game (not tunable: the
tunable rules, such as ring sizes, the token budget and the n-gram settings, are
`Config.game`).

Tokens are single characters: atoms, `(` `)`, `=` `#` and the ring digits. Atom letters are
the State token vocabulary: `U` = S(=O)(=O), `M` = S(=O), `L` = Cl, `W` = C(F)(F)(F) are
"shortcut" atoms (a whole group written as one token); digits are ring labels.
"""

from typing import Tuple

ATOMS = ['C', 'O', 'N', 'F', 'S', 'P', 'U', 'M', 'L', 'W']
NUMBERS = ['1', '2', '3', '4', '5', '6', '7', '8', '9']
ATOM_SET = frozenset(ATOMS)          # hot paths test membership many times per move
NUMBER_SET = frozenset(NUMBERS)

# The atoms the generator offers, in the order their moves are listed ('P' is in the
# vocabulary but never generated, as in the original implementation).
ATOM_CANDIDATES = ('C', 'O', 'F', 'N', 'S', 'U', 'M', 'L', 'W')

# What each shortcut token stands for in the final SMILES, and the element through which it
# binds (the atom the bond table below sees when `game.shortcuts_use_bond_table` is on).
SHORTCUTS = {'U': 'S(=O)(=O)', 'M': 'S(=O)', 'L': 'Cl', 'W': 'C(F)(F)(F)'}
SHORTCUT_ELEMENT = {'U': 'S', 'M': 'S', 'L': 'Cl', 'W': 'C'}

# (carbon, nitrogen, oxygen) atoms behind one token, shortcut groups expanded.
ATOM_COUNTS = {
    'C': (1, 0, 0), 'W': (1, 0, 0), 'N': (0, 1, 0), 'O': (0, 0, 1), 'M': (0, 0, 1), 'U': (0, 0, 2),
}

# Free valence an atom keeps once it is bonded to its predecessor by a single bond (what is
# left for the next bond; a double bond takes one more, a triple bond two).
ATOM_COVALENCE = {
    'C': 3, 'N': 2, 'O': 1, 'F': 0, 'S': 1, 'U': 1, 'M': 1, 'L': 0, 'W': 0,
}

# Atoms that take no further bond after a single bond (F, Cl, CF3): they can only end a
# chain, so they are not offered where the molecule has to go on.
TERMINAL_ATOMS = frozenset({'F', 'L', 'W'})
# Atoms that are terminal as soon as a double bond holds them (=O, =S(=O)(=O) ...), and that
# the rules also keep out of a few places where a single-bonded one would be too much.
OXO_ATOMS = frozenset({'O', 'U', 'M'})

# Bond whitelist: (atom, atom, bond order) pairs that may be bonded, in either order. It is
# checked when an atom is added (against the atom it attaches to) and when a ring is closed.
# It also holds pairs of elements the vocabulary does not use (B, c, I, Cl only through the
# shortcut tokens; see `bond_allowed`).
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
    ('C', 'Cl', 1),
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
_BOND_PAIRS = frozenset({(a, b, order) for a, b, order in LEGAL_BONDS} | {(b, a, order) for a, b, order in LEGAL_BONDS})


def bond_allowed(atom: str, anchor: str, order: int, shortcuts_use_bond_table: bool = False) -> bool:
    """May `atom` be bonded to `anchor` with a bond of this order?

    By default the shortcut tokens (U M L W) are exempt from the whitelist when they are the NEW
    atom, and nothing may follow a shortcut token except another shortcut token (the table has
    no entry for the token letters): sulfonyl and sulfinyl groups (U, M) end a chain, as do
    Cl and CF3. With `shortcuts_use_bond_table` the table sees the element each shortcut stands
    for (S, S, Cl, C), as new atom and as anchor, so the shortcuts follow the same chemistry as
    the plain atoms (S bonds C or N, not O singly, ...; a group that keeps a free valence, U and
    M, may then be followed by an atom)."""
    if shortcuts_use_bond_table:
        atom = SHORTCUT_ELEMENT.get(atom, atom)
        anchor = SHORTCUT_ELEMENT.get(anchor, anchor)
    elif atom in SHORTCUTS:
        return True
    return (atom, anchor, order) in _BOND_PAIRS
