"""Ring geometry of a token list (pure functions, no State): what a ring closure would form.

A ring is opened by a digit written right after an atom (or after the `=` of a ring bond) and
closed by the same digit later; `(...)` branches are written inside it. Three questions are
asked of the tokens written so far:

* `ring_text_stats`: how long is the ring in the TEXT (atoms written along the chain between
  the two digits)? It is the measure of the original generator (forced closure, ring-size prior).
* `ring_graph` + `distances`: how big is the ring really, i.e. the shortest cycle the closing
  bond would form on the molecule? (A ring around an inner, already closed ring is smaller
  than the text between its digits.) This is the measure of the size limits.
* `unclosable` is in State (it needs the bookkeeping lists).
"""

from typing import Optional

from game.rules import ATOM_SET, NUMBER_SET


def ring_text_stats(tokens: list, digit: str) -> tuple:
    """(written_len, proper_atoms, bond_cost) of the open ring `digit`, read backwards from the
    end of the tokens to its opening digit.

    written_len: atoms on the chain from the opener to the current atom, both included, branches
    that were closed along the way not counted. proper_atoms: those of them that do not lie
    inside an inner ring (between its two digits). bond_cost: 2 if the ring bond is double
    (`=` written before the opening digit), else 1: the valence closing the ring costs."""
    level = 0           # branch depth below the current position (0 = the chain we are on)
    atoms = improper = 0
    inner = []          # digits of inner rings seen between the end and the opener
    i = len(tokens) - 1
    while tokens[i] != digit:
        token = tokens[i]
        if token in NUMBER_SET:
            if token in inner:
                inner.pop()
            else:
                inner.append(token)
        elif token == ')':
            level -= 1
        elif token == '(':
            level = min(level + 1, 0)
        elif token in ATOM_SET and level == 0:
            atoms += 1
            if inner:
                improper += 1
        i -= 1
    return atoms + 1, atoms - improper, (2 if tokens[i - 1] == '=' else 1)


def ring_graph(tokens: list) -> tuple:
    """(adjacency, current atom, parent atoms, openers) of the molecule written so far.
    Atoms are numbered in writing order; the bonds are the chain bonds, the branches and the ring
    bonds already closed (an open ring has no bond yet). `current` is the atom the next token
    attaches to, `parents` the atoms the enclosing branches hang from, `openers` maps each open
    ring digit to the atom that carries it. A ring digit written right after '(' belongs to the
    atom before the '(' (the final SMILES turns `(3)` into `3`), which this bookkeeping
    reproduces."""
    adjacency, current, parents, openers = [], None, [], {}
    for token in tokens:
        if token in ATOM_SET:
            adjacency.append([])
            index = len(adjacency) - 1
            if current is not None:
                adjacency[current].append(index)
                adjacency[index].append(current)
            current = index
        elif token == '(':
            parents.append(current)
        elif token == ')':
            current = parents.pop()
        elif token in NUMBER_SET:
            if token in openers:
                other = openers.pop(token)
                adjacency[current].append(other)
                adjacency[other].append(current)
            else:
                openers[token] = current
    return [tuple(neighbours) for neighbours in adjacency], current, tuple(parents), openers


def extend_graph(graph: tuple, token: str) -> tuple:
    """The ring graph after one more token, from the graph before it (the same result as
    `ring_graph` of the longer token list, without reading the whole list again). The graph is
    never changed in place: the parts that change are copied, the rest is shared, so every state
    can keep the graph of its own tokens."""
    adjacency, current, parents, openers = graph
    if token in ATOM_SET:
        index = len(adjacency)
        if current is None:
            return adjacency + [()], index, parents, openers
        adjacency = adjacency[:]
        adjacency[current] += (index,)
        adjacency.append((current,))
        return adjacency, index, parents, openers
    if token == '(':
        return adjacency, current, parents + (current,), openers
    if token == ')':
        return adjacency, parents[-1], parents[:-1], openers
    if token in NUMBER_SET:
        if token in openers:
            other = openers[token]
            adjacency = adjacency[:]
            adjacency[current] += (other,)
            adjacency[other] += (current,)
            return adjacency, current, parents, {ring: atom for ring, atom in openers.items() if ring != token}
        return adjacency, current, parents, {**openers, token: current}
    return graph


def distances(adjacency: list, source: int, extra: Optional[list] = None, limit: Optional[int] = None) -> dict:
    """Breadth-first distances from `source`, as {atom: distance} (an atom that is not in it is
    unreachable). `extra` is a list of atoms that are all linked to one imaginary atom (numbered
    len(adjacency)), i.e. at distance 2 from each other. With `limit` only the distances up to it
    are found: the callers that only ask whether something is within reach need nothing else."""
    count = len(adjacency)
    distance = {source: 0}
    queue = [source]
    for x in queue:
        d = distance[x]
        if limit is not None and d >= limit:
            continue
        for y in (adjacency[x] if x < count else extra):
            if y not in distance:
                distance[y] = d + 1
                queue.append(y)
        if extra and x in extra and count not in distance:
            distance[count] = d + 1
            queue.append(count)
    return distance
