"""The molecule as a graph, grown one atom at a time (a second generator, next to game.smiles_gen.State).

State: the atoms (symbol, charge) and bonds so far. Growth is breadth-first: the FOCUS is the oldest atom
that may still get neighbours (atoms before it are "grown": nothing more is added to them, except ring
closures, which any atom with a free valence can receive). There are no ring digits and no open rings or
branches: a ring is made by a CLOSURE between the focus and an earlier atom, so the ring size is the
shortest cycle through the new bond (exact), and every state is already a molecule: STOP fills every
free valence with hydrogen.

Moves (namedtuple Move(kind, a, b, c)):
  start    (element, charge)               the first atom of the molecule (`first_atom: any`; the empty state's only moves)
  atom     (element, charge, bond order)   a new atom bonded to the focus
  unit     (unit index, attach position)   an aromatic ring from the catalogue, bonded to the focus by a single bond
  fuse     (classes, atom, atom)           an aromatic ring grown on an aromatic bond (focus, atom), tail from focus to atom;
                                           a fusion atom is a plain aromatic carbon or an aromatic nitrogen without a substituent
                                           (which becomes a bridgehead nitrogen: indolizine, pyrrolotriazine, ...)
  close    (partner, bond order)           a bond between the focus and another atom (a new ring)
  advance                                  the focus gets no more neighbours; the next atom becomes the focus
  stop                                     the molecule is finished

Legality (the only hard rules; everything else is a prior, not written yet):
  * every atom has an environment the data allows (graphgame.model): a finished atom has an entry in
    `hfill`; an atom that may still grow has a finishing weight `W`; a move is illegal when an atom would
    be left that cannot be finished, hence no dead end exists;
  * the lightest finished molecule that the state can still become weighs at most `max_mol_weight`, and
    when it is below `min_mol_weight` the molecule can still grow (an atom that takes one more carbon);
  * aromatic atoms exist only inside units; an aromatic ring system must stay kekulizable;
  * a closure makes a ring of `min_ring_size`..`max_ring_size` atoms, and `max_rings` / `max_ring_system`
    hold (the caps are the data's unless the config overrides them); no triple bond in a ring under 8 atoms.
"""

import logging
from collections import OrderedDict, deque, namedtuple

from rdkit import Chem

from graphgame.config import GraphGameConfig
from graphgame.model import BOND_AROMATIC, CLASS_INFO, H_MASS, INF, Model, element_of, kekulizable, mass_of, nlabel

logger = logging.getLogger(__name__)

_ELEMENT_CODE = {"C": 0, "N": 1, "O": 2, "S": 3, "F": 4, "Cl": 5}


class Move(namedtuple("Move", "kind a b c")):
    """A move (see the module docstring). `move_type` (0-11) is the class NRPA keeps a policy weight for."""
    __slots__ = ()

    @property
    def move_type(self) -> int:
        if self.kind in ("atom", "start"):
            return _ELEMENT_CODE.get(self.a, 6)
        return {"unit": 7, "fuse": 8, "close": 9, "advance": 10, "stop": 11}[self.kind]


_ADVANCE = Move("advance", 0, 0, 0)
_STOP = Move("stop", 0, 0, 0)
_BOND_TYPES = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}


class _Unit:
    """An aromatic ring of the catalogue, ready to be attached at one of its positions."""

    def __init__(self, classes, model: Model):
        self.classes = classes
        n = len(classes)
        self.symbols = [CLASS_INFO[c][0] for c in classes]
        self.pi = [CLASS_INFO[c][1] for c in classes]
        self.sub = [CLASS_INFO[c][2] for c in classes]
        self.exo = [CLASS_INFO[c][3] for c in classes]
        self.keys = []
        for q in range(n):
            nbrs = [(BOND_AROMATIC, self.symbols[(q - 1) % n]), (BOND_AROMATIC, self.symbols[(q + 1) % n])]
            if self.exo[q]:
                nbrs.append((2, self.exo[q]))
            self.keys.append((self.symbols[q], 0, tuple(sorted(nbrs))))
        self.exo_cost = sum(model.W.get((e, 0, ((2, self.symbols[q]),)), INF) for q, e in enumerate(self.exo) if e)
        self.cost = [model.W.get(k, INF) for k in self.keys]
        seen, self.positions = set(), []
        for p in range(n):
            if not self.sub[p]:
                continue
            forward = tuple(classes[(p + k) % n] for k in range(n))
            backward = tuple(classes[(p - k) % n] for k in range(n))
            signature = min(forward, backward)
            if signature not in seen:
                seen.add(signature)
                self.positions.append(p)
        self.usable = INF not in self.cost and self.exo_cost < INF
        self.takes_carbon = [self.sub[q] and model.can_take_carbon(self.keys[q]) for q in range(n)]


class _Decision:
    """What depends on a state alone and what every decision of a playout needs: its legal moves and, filled in when asked for, their
    signatures, playout priors and policy codes. Equal states share one (the state cache), so the work is done once per state."""
    __slots__ = ("moves", "sigs", "counts", "prior_of", "priors", "codes")

    def __init__(self, moves):
        self.moves = moves
        self.sigs = self.counts = self.prior_of = self.priors = self.codes = None


class _FuseSite:
    """What the fusions on one aromatic bond (f, g) share: the finishing weights of the two atoms, the aromatic system
    they belong to and which tails keep it kekulizable. Built once per bond and state instead of once per tail."""

    def __init__(self, state, f, g, cap_total, cap_f, bridgehead):
        self.f, self.g, self.bridgehead = f, g, bridgehead
        self.wf, self.wg = state._cost(f), state._cost(g)
        self.cap_base = cap_total - cap_f - state._takes_carbon(g, state._key(g))
        self._wf2, self._wg2, self._context = {}, {}, None

    def w_f2(self, state, symbol):
        w = self._wf2.get(symbol)
        if w is None:
            w = self._wf2[symbol] = state._cost(self.f, state._key(self.f, ((BOND_AROMATIC, symbol),)))
        return w

    def w_g2(self, state, symbol):
        w = self._wg2.get(symbol)
        if w is None:
            w = self._wg2[symbol] = state._cost(self.g, state._key(self.g, ((BOND_AROMATIC, symbol),)))
        return w

    def kekulizable(self, state, classes) -> bool:
        """Can the aromatic system through f and g, with a ring of `classes` grown on the bond, still be kekulized?"""
        if self._context is None:
            self._context = state._aromatic_context(self.f, self.g)
        pi, edges, key = self._context
        pattern = tuple(CLASS_INFO[c][1] for c in classes)
        if (len(pi) + sum(pattern)) % 2:          # every pi atom needs a double bond: an odd count has no perfect matching
            return False
        memo = state._KEKULE
        result = memo.get((key, pattern))
        if result is None:
            atoms = set(pi)
            edge_list = list(edges)
            previous = self.f
            for q, flag in enumerate(pattern):    # the tail's atoms are labelled -1, -2, ...: only the structure matters
                if flag:
                    atoms.add(-1 - q)
                edge_list.append((previous, -1 - q))
                previous = -1 - q
            edge_list.append((previous, self.g))
            result = kekulizable(atoms, edge_list)
            if len(memo) >= state._KEKULE_MAX:
                memo.clear()
            memo[(key, pattern)] = result
        return result


class GraphState:
    MODEL: Model = None
    CFG: GraphGameConfig = None
    CAPS: dict = None
    UNITS: list = []
    PRIOR = None                  # graphgame.prior.Prior or None (uniform priors)
    _UNIT_ROWS: list = []
    _ATTACH: dict = {}            # (unit, position, label of the focus) -> finishing weight of the attached ring atom
    _TAILS: dict = {}             # fused tail (classes) -> its state-independent costs
    _KEKULE: dict = {}            # (aromatic component, pi pattern of a tail) -> kekulizable?
    _KEKULE_MAX = 200_000
    _CACHE = None                 # OrderedDict: state key -> _Decision, least recently used first (None = no cache); `graph.state_cache` entries

    @classmethod
    def configure(cls, model: Model, cfg: GraphGameConfig = None, prior=None):
        cls.MODEL = model
        cls.PRIOR = prior
        cls.CFG = cfg or GraphGameConfig()
        cls.CAPS = cls.CFG.resolved_caps(model)
        cls.UNITS = [u for u in (_Unit(c, model) for c in model.units) if u.usable]
        cls._UNIT_ROWS = [(index, p, unit.symbols[p], unit.keys[p][2], sum(unit.cost), unit.cost[p], unit.exo_cost,
                           sum(1 for q in range(len(unit.classes)) if q != p and unit.takes_carbon[q]), len(unit.classes))
                          for index, unit in enumerate(cls.UNITS) for p in unit.positions]
        cls._ATTACH, cls._TAILS, cls._KEKULE = {}, {}, {}        # memos that depend on the model only
        cls._CACHE = OrderedDict() if cls.CFG.state_cache > 0 else None

    # ------------------------------------------------------------------ construction

    @classmethod
    def new(cls) -> "GraphState":
        """The start state: empty (the first move chooses the first atom) or, with `first_atom: carbon`, one carbon."""
        s = cls()
        s.focus, s.rings, s.stopped, s.seq = 0, [], False, []
        if cls.CFG.first_atom == "carbon":
            s.el, s.charge, s.pi, s.sub, s.nbrs = ["C"], [0], [False], [True], [[]]
            s.lb = cls.MODEL.W.get(("C", 0, ()), INF)
            if s.lb == INF:
                raise ValueError("the model cannot finish a molecule that starts with a carbon")
        else:
            s.el, s.charge, s.pi, s.sub, s.nbrs = [], [], [], [], []
            s.lb = 0.0
            if not cls.MODEL.starts:
                raise ValueError("the model has no atom a molecule can start from")
        s._reset_memos()
        return s

    def _reset_memos(self):
        self._entry = None       # the _Decision of this state (moves, signatures, priors, codes), from the state cache
        self._smiles = None
        self._kc = {}            # atom -> its environment key
        self._trees = {}         # atom -> shortest-path tree
        self._rg = {}            # atoms -> number of existing rings they join (ring system size)
        self._mw = False         # molecular weight (False = not computed)

    def clone(self) -> "GraphState":
        s = self.__class__.__new__(self.__class__)
        s.el, s.charge, s.pi, s.sub = list(self.el), list(self.charge), list(self.pi), list(self.sub)
        s.nbrs = [list(x) for x in self.nbrs]
        s.focus, s.rings, s.stopped, s.lb = self.focus, list(self.rings), self.stopped, self.lb
        s.seq = list(self.seq)
        s._reset_memos()
        return s

    def __getstate__(self):
        state = dict(self.__dict__)
        for name in ("_entry", "_smiles", "_kc", "_trees", "_rg", "_mw"):       # memos are not part of the state
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reset_memos()

    # ------------------------------------------------------------------ small helpers

    def _label(self, i):
        """How atom i appears in the environment of its neighbours (see model.nlabel)."""
        return nlabel(self.el[i], self.charge[i])

    def _key(self, i, extra=None):
        """(symbol, charge, sorted (bond, neighbour label)) of atom i, plus the `extra` neighbours it would get."""
        base = self._kc.get(i)
        if base is None:
            nbrs = [(b, self._label(j)) for j, b in self.nbrs[i]]
            nbrs.sort()
            base = self._kc[i] = (self.el[i], self.charge[i], tuple(nbrs))
        if not extra:
            return base
        nbrs = list(base[2])
        nbrs.extend(extra)
        nbrs.sort()
        return (base[0], base[1], tuple(nbrs))

    def _cost(self, i, key=None):
        """Finishing weight of atom i (INF: cannot be finished)."""
        table = self.MODEL.W if i >= self.focus else self.MODEL.Wh
        return table.get(key if key is not None else self._key(i), INF)

    def _takes_carbon(self, i, key):
        return i >= self.focus and self.sub[i] and self.MODEL.can_take_carbon(key)

    def _ring_ok(self, size, atoms) -> bool:
        caps = self.CAPS
        if not caps["min_ring_size"] <= size <= caps["max_ring_size"] or len(self.rings) + 1 > caps["max_rings"]:
            return False
        return self._rings_joined(atoms) + 1 <= caps["max_ring_system"]

    def _rings_joined(self, atoms) -> int:
        """How many existing rings are connected to `atoms` through shared atoms (memo per state)."""
        atoms = tuple(atoms)
        count = self._rg.get(atoms)
        if count is None:
            group, joined, grew = [False] * len(self.rings), set(atoms), True
            while grew:
                grew = False
                for k, ring in enumerate(self.rings):
                    if not group[k] and ring & joined:
                        group[k], grew = True, True
                        joined |= ring
            count = self._rg[atoms] = sum(group)
        return count

    def _accepts_ok(self, after_lb, after_cap) -> bool:
        """The invariants of a state: weight within the maximum, and growth possible while below the minimum."""
        cfg = self.CFG
        return after_lb <= cfg.max_mol_weight + 1e-9 and (after_lb >= cfg.min_mol_weight - 1e-9 or after_cap >= 1)

    # ------------------------------------------------------------------ legal moves

    def _decision(self) -> _Decision:
        """The legal moves of this state (and what is derived from them), computed once per state: equal states, e.g. the early states
        of many playouts, share one entry of the state cache. The key holds everything the moves are computed from."""
        entry = self._entry
        if entry is None:
            cache = self._CACHE
            if cache is None:
                entry = _Decision(self._compute_moves())
            else:
                key = (tuple(self.el), tuple(self.charge), tuple(self.pi), tuple(self.sub), tuple(map(tuple, self.nbrs)),
                       self.focus, tuple(self.rings), self.stopped)
                entry = cache.get(key)
                if entry is None:
                    entry = cache[key] = _Decision(self._compute_moves())
                    if len(cache) > self.CFG.state_cache:
                        cache.popitem(last=False)
                else:
                    cache.move_to_end(key)
            self._entry = entry
        return entry

    def legal_moves(self) -> list:
        return list(self._decision().moves)

    def terminal(self) -> bool:
        return self.stopped

    def move_log_priors(self) -> list:
        """Log-weight of each legal move for the playouts (heuristic_weight x this): from the fitted prior, else 0."""
        entry = self._decision()
        if self.PRIOR is None or not entry.moves:
            return [0.0] * len(entry.moves)
        if entry.prior_of is not self.PRIOR:
            entry.priors, entry.prior_of = self.PRIOR.log_priors(self, entry.moves), self.PRIOR
        return list(entry.priors)

    def policy_codes(self, moves) -> list:
        """(global, coarse, full, shape) table keys of every move, for GNRPA's adaptive policy (graphgame.prior.policy_codes)."""
        from graphgame.prior import policy_codes
        entry = self._entry
        if entry is not None and (moves is entry.moves or moves == entry.moves):
            if entry.codes is None:
                entry.codes = policy_codes(self, entry.moves)
            return list(entry.codes)
        return policy_codes(self, moves)

    def _compute_moves(self) -> list:
        if self.stopped:
            return []
        if not self.el:
            return self._start_moves()
        moves = []
        n = len(self.el)
        if self.focus < n:
            cap_total = sum(1 for i in range(self.focus, n) if self._takes_carbon(i, self._key(i)))
            f = self.focus
            kf = self._key(f)
            wf = self.MODEL.W.get(kf, INF)
            cap_f = self._takes_carbon(f, kf)
            moves += self._atom_moves(f, kf, wf, cap_total, cap_f)
            moves += self._unit_moves(f, kf, wf, cap_total, cap_f)
            moves += self._fuse_moves(f, cap_total, cap_f)
            moves += self._closure_moves(f, cap_total, cap_f)
            if kf in self.MODEL.Wh:
                after_lb = self.lb - wf + self.MODEL.Wh[kf]
                if self._accepts_ok(after_lb, cap_total - cap_f):
                    moves.append(_ADVANCE)
        if self._can_stop():
            moves.append(_STOP)
        if not moves:
            logger.error("graph generator dead end: no legal move (atoms %s)", self.el)
        return moves

    def _start_moves(self) -> list:
        """The first atom: any type the data can finish (a bare atom has a finishing weight) within the weight bounds."""
        out = []
        for element, charge in self.MODEL.starts:
            key = (element, charge, ())
            if self._accepts_ok(self.MODEL.W[key], 1 if self.MODEL.can_take_carbon(key) else 0):
                out.append(Move("start", element, charge, 0))
        return out

    def _can_stop(self) -> bool:
        if not self.el:
            return False
        hfill = self.MODEL.hfill
        total = 0.0
        for i in range(len(self.el)):
            key = self._key(i)
            if key not in hfill:
                return False
            total += self.MODEL.Wh[key]
        return total >= self.CFG.min_mol_weight - 1e-9

    def _atom_moves(self, f, kf, wf, cap_total, cap_f):
        if not self.sub[f]:
            return []
        out = []
        aromatic = self.el[f].islower()
        for element, charge in self.MODEL.types:
            for bond in ((1,) if aromatic else (1, 2, 3)):
                k2 = self._key(f, ((bond, nlabel(element, charge)),))
                w2 = self.MODEL.W.get(k2)
                child = (element, charge, ((bond, self._label(f)),))
                wc = self.MODEL.W.get(child)
                if w2 is None or wc is None:
                    continue
                cap2 = cap_total - cap_f + self._takes_carbon(f, k2) + self.MODEL.can_take_carbon(child)
                if self._accepts_ok(self.lb - wf + w2 + wc, cap2):
                    out.append(Move("atom", element, charge, bond))
        return out

    def _unit_moves(self, f, kf, wf, cap_total, cap_f):
        if not self.sub[f]:
            return []
        out, lab, base = [], self._label(f), cap_total - cap_f
        W, attach_memo, by_symbol, ring_ok = self.MODEL.W, self._ATTACH, {}, {}
        for index, p, symbol, tail_nbrs, cost_sum, cost_p, exo_cost, new_cap, n in self._UNIT_ROWS:
            got = by_symbol.get(symbol)
            if got is None:                       # the focus atom with this ring atom as a new neighbour
                k2 = self._key(f, ((1, symbol),))
                got = by_symbol[symbol] = (W.get(k2), self._takes_carbon(f, k2))
            w2, takes = got
            if w2 is None:
                continue
            memo_key = (index, p, lab)
            wa = attach_memo.get(memo_key, False)
            if wa is False:                       # the ring atom with the focus atom as a neighbour
                wa = attach_memo[memo_key] = W.get((symbol, 0, tuple(sorted(tail_nbrs + ((1, lab),)))))
            if wa is None:
                continue
            lb2 = self.lb - wf + w2 + wa + cost_sum - cost_p + exo_cost
            if not self._accepts_ok(lb2, base + takes + new_cap):
                continue
            ok = ring_ok.get(n)
            if ok is None:
                ok = ring_ok[n] = self._ring_ok(n, ())
            if ok:
                out.append(Move("unit", index, p, 0))
        return out

    def _plain_aromatic_carbon(self, i) -> bool:
        key = self._key(i)
        return key[0] == "c" and key[1] == 0 and len(key[2]) == 2 and key[2][0][0] == BOND_AROMATIC == key[2][1][0] and self.sub[i]

    def _bridgehead_candidate(self, i) -> bool:
        """An aromatic nitrogen of an existing ring without a substituent (two aromatic bonds): a ring fused on one of
        its bonds makes it a bridgehead nitrogen (three aromatic bonds, no hydrogen; its pi electrons stay in the lone pair)."""
        key = self._key(i)
        return key[0] in ("n", "nh") and key[1] == 0 and len(key[2]) == 2 and all(b == BOND_AROMATIC for b, _ in key[2])

    def _fuse_moves(self, f, cap_total, cap_f):
        if not self.MODEL.tails or not (self._plain_aromatic_carbon(f) or self._bridgehead_candidate(f)):
            return []
        out = []
        f_bridge = self._bridgehead_candidate(f)
        for g, bond in self.nbrs[f]:
            if bond != BOND_AROMATIC:
                continue
            g_bridge = self._bridgehead_candidate(g)
            if not (self._plain_aromatic_carbon(g) or (g_bridge and not f_bridge)):
                continue
            site = _FuseSite(self, f, g, cap_total, cap_f, f_bridge or g_bridge)
            for tail in self.MODEL.tails:
                for classes in ((tail,) if tail == tail[::-1] else (tail, tail[::-1])):      # both orientations, one when symmetric
                    move = self._fuse_if_legal(site, classes)
                    if move:
                        out.append(move)
        return out

    def _fuse_bridgehead_if_legal(self, site, classes):
        """A fusion with a nitrogen atom: that atom changes type (pyridine / pyrrole type -> bridgehead) and so do the
        environments of its neighbours, so the result is judged on a trial copy instead of incrementally."""
        f, g = site.f, site.g
        if not self._ring_ok(len(classes) + 2, (f, g)):
            return None
        if not site.kekulizable(self, classes):
            return None
        trial = self.clone()
        trial._add_tail(classes, f, g)
        trial._reset_memos()
        lb = sum(trial._cost(i) for i in range(len(trial.el)))
        cap = sum(1 for i in range(trial.focus, len(trial.el)) if trial._takes_carbon(i, trial._key(i)))
        return Move("fuse", classes, f, g) if self._accepts_ok(lb, cap) else None

    def _fuse_if_legal(self, site, classes):
        if site.bridgehead:
            return self._fuse_bridgehead_if_legal(site, classes)
        info = self._tail_info(classes)
        if info is None:
            return None
        symbols, costs, new_cap, _ = info
        f, g = site.f, site.g
        w_f2, w_g2 = site.w_f2(self, symbols[0]), site.w_g2(self, symbols[-1])
        if INF in (site.wf, site.wg, w_f2, w_g2):
            return None
        lb2 = self.lb - site.wf - site.wg + w_f2 + w_g2
        for cost in costs:
            lb2 += cost
        if not self._accepts_ok(lb2, site.cap_base + new_cap) or not self._ring_ok(len(classes) + 2, (f, g)):
            return None
        if not site.kekulizable(self, classes):
            return None
        return Move("fuse", classes, f, g)

    def _tail_info(self, classes):
        """(symbols, finishing costs in the order they are added, atoms that can take a carbon, pi pattern) of a fused tail,
        or None when one of its atoms cannot be finished; depends on the model only."""
        info = self._TAILS.get(classes, False)
        if info is False:
            m = len(classes)
            symbols = [CLASS_INFO[c][0] for c in classes]
            W, costs, new_cap, info = self.MODEL.W, [], 0, None
            for q, c in enumerate(classes):
                before = symbols[q - 1] if q else "c"
                after = symbols[q + 1] if q + 1 < m else "c"
                nbrs = [(BOND_AROMATIC, before), (BOND_AROMATIC, after)]
                if CLASS_INFO[c][3]:
                    nbrs.append((2, CLASS_INFO[c][3]))
                    cost = W.get((CLASS_INFO[c][3], 0, ((2, symbols[q]),)), INF)
                    if cost == INF:
                        break
                    costs.append(cost)
                key = (symbols[q], 0, tuple(sorted(nbrs)))
                cost = W.get(key, INF)
                if cost == INF:
                    break
                costs.append(cost)
                new_cap += CLASS_INFO[c][2] and self.MODEL.can_take_carbon(key)
            else:
                info = (symbols, costs, new_cap, tuple(CLASS_INFO[c][1] for c in classes))
            self._TAILS[classes] = info
        return info

    def _aromatic_context(self, f, g):
        """(pi atoms, edges, hashable key) of the aromatic system through the bond (f, g), for the kekulization test."""
        component, stack = {f, g}, [f, g]
        while stack:
            u = stack.pop()
            for v, b in self.nbrs[u]:
                if b == BOND_AROMATIC and v not in component:
                    component.add(v)
                    stack.append(v)
        pi = {i for i in component if self.pi[i]}
        pi -= {i for i in (f, g) if self.el[i] in ("n", "nh")}      # a fusion nitrogen keeps its lone pair: no double bond
        edges = tuple(sorted((u, v) for u in component for v, b in self.nbrs[u] if b == BOND_AROMATIC and u < v))
        return pi, edges, (tuple(sorted(pi)), edges, f, g)

    def _aromatic_components(self):
        comp, label = {}, 0
        for i in range(len(self.el)):
            if self.el[i].islower() and i not in comp:
                stack = [i]
                comp[i] = label
                while stack:
                    u = stack.pop()
                    for v, b in self.nbrs[u]:
                        if b == BOND_AROMATIC and v not in comp:
                            comp[v] = label
                            stack.append(v)
                label += 1
        return comp

    def _paths_from(self, f):
        """Shortest-path tree from f, as far as the largest ring needs: {atom: (distance, parent, bond)}."""
        tree = self._trees.get(f)
        if tree is not None:
            return tree
        limit = self.CAPS["max_ring_size"] - 1
        tree = self._trees[f] = {f: (0, None, 0)}
        queue = deque([f])
        while queue:
            u = queue.popleft()
            d = tree[u][0]
            if d >= limit:
                continue
            for v, b in self.nbrs[u]:
                if v not in tree:
                    tree[v] = (d + 1, u, b)
                    queue.append(v)
        return tree

    def _closure_moves(self, f, cap_total, cap_f):
        if not self.sub[f] or len(self.el) < 3:
            return []
        out = []
        tree = self._paths_from(f)
        aromatic_comp = None
        aromatic_rings = [r for r in self.rings if all(self.el[i].islower() for i in r)]
        kf = self._key(f)
        wf = self.MODEL.W.get(kf, INF)
        for j, (d, _, _) in tree.items():
            size = d + 1
            if d < 2 or not self.sub[j] or size < self.CAPS["min_ring_size"]:
                continue
            path = self._path(tree, j)
            if size < 8 and 3 in self._path_bonds(tree, j):
                continue
            if size < self.CFG.aromatic_bridge_min_ring and self._bridges_an_aromatic_ring(path, aromatic_rings):
                continue
            if self.el[f].islower() and self.el[j].islower():
                aromatic_comp = aromatic_comp or self._aromatic_components()
                if aromatic_comp[f] == aromatic_comp[j]:
                    continue
            if not self._ring_ok(size, path):
                continue
            wj = self._cost(j)
            for bond in ((1,) if self.el[f].islower() or self.el[j].islower() else (1, 2)):
                kf2, kj2 = self._key(f, ((bond, self._label(j)),)), self._key(j, ((bond, self._label(f)),))
                w_f2, w_j2 = self.MODEL.W.get(kf2), self._cost(j, kj2)
                if w_f2 is None or w_j2 == INF:
                    continue
                cap2 = (cap_total - cap_f - self._takes_carbon(j, self._key(j)) + self._takes_carbon(f, kf2)
                        + self._takes_carbon(j, kj2))
                if self._accepts_ok(self.lb - wf - wj + w_f2 + w_j2, cap2):
                    out.append(Move("close", j, bond, 0))
        return out

    @staticmethod
    def _bridges_an_aromatic_ring(path, aromatic_rings) -> bool:
        """Does the new cycle run across an aromatic ring: three consecutive atoms of it in one aromatic ring,
        the middle one in no other aromatic ring? (Fusing a ring on ONE bond of an aromatic ring is fine, and so
        is a path through a fusion atom, as in acenaphthene.)"""
        for u, m, v in zip(path, path[1:], path[2:]):
            inside = [ring for ring in aromatic_rings if m in ring]
            if len(inside) == 1 and u in inside[0] and v in inside[0]:
                return True
        return False

    @staticmethod
    def _path(tree, j):
        out = []
        while j is not None:
            out.append(j)
            j = tree[j][1]
        return out

    @staticmethod
    def _path_bonds(tree, j):
        out = []
        while tree[j][1] is not None:
            out.append(tree[j][2])
            j = tree[j][1]
        return out

    # ------------------------------------------------------------------ play

    def play(self, move: Move):
        self.seq.append(move)
        kind = move.kind
        if kind == "start":
            self._add_atom(move.a, move.b)
        elif kind == "atom":
            self._add_atom(move.a, move.b)
            self._bond(self.focus, len(self.el) - 1, move.c)
        elif kind == "unit":
            self._add_unit(self.UNITS[move.a], move.b)
        elif kind == "fuse":
            self._add_tail(move.a, move.b, move.c)
        elif kind == "close":
            tree = self._paths_from(self.focus)
            self.rings.append(frozenset(self._path(tree, move.a)))
            self._bond(self.focus, move.a, move.b)
        elif kind == "advance":
            self.focus += 1
        elif kind == "stop":
            self.stopped = True
        else:
            raise ValueError(f"unknown move {move!r}")
        self._reset_memos()
        self.lb = sum(self._cost(i) for i in range(len(self.el)))

    def _add_atom(self, symbol, charge, pi=False, sub=True):
        self.el.append(symbol)
        self.charge.append(charge)
        self.pi.append(pi)
        self.sub.append(sub)
        self.nbrs.append([])

    def _bond(self, a, b, order):
        self.nbrs[a].append((b, order))
        self.nbrs[b].append((a, order))

    def _add_unit(self, unit, position):
        n = len(unit.classes)
        base = len(self.el)
        order = [(position + k) % n for k in range(n)]
        for q in order:
            self._add_atom(unit.symbols[q], 0, unit.pi[q], unit.sub[q])
        for k in range(n):
            self._bond(base + k, base + (k + 1) % n, BOND_AROMATIC)
        self._bond(self.focus, base, 1)
        for k, q in enumerate(order):
            if unit.exo[q]:
                self._add_atom(unit.exo[q], 0)
                self._bond(base + k, len(self.el) - 1, 2)
        self.rings.append(frozenset(range(base, base + n)))

    def _add_tail(self, classes, f, g):
        base = len(self.el)
        previous = f
        for q, c in enumerate(classes):
            symbol, pi, sub, exo = CLASS_INFO[c]
            self._add_atom(symbol, 0, pi, sub)
            self._bond(previous, base + q, BOND_AROMATIC)
            previous = base + q
        self._bond(previous, g, BOND_AROMATIC)
        for q, c in enumerate(classes):
            if CLASS_INFO[c][3]:
                self._add_atom(CLASS_INFO[c][3], 0)
                self._bond(base + q, len(self.el) - 1, 2)
        self.rings.append(frozenset([f, g] + list(range(base, base + len(classes)))))
        for i in (f, g):                              # the fusion atoms take no substituent any more
            self.sub[i] = False
            if self.el[i] in ("n", "nh"):             # a fusion nitrogen is a bridgehead (three aromatic bonds, no double bond)
                self.el[i], self.pi[i] = "nh", False

    # ------------------------------------------------------------------ the molecule

    def is_complete(self) -> bool:
        hfill = self.MODEL.hfill
        return bool(self.el) and all(self._key(i) in hfill for i in range(len(self.el)))

    def mol_weight(self) -> float:
        """Weight with every free valence filled by hydrogen (None while some atom cannot be filled)."""
        if self._mw is False:
            total = 0.0
            for i in range(len(self.el)):
                nh = self.MODEL.hfill.get(self._key(i))
                if nh is None:
                    total = None
                    break
                total += mass_of(self.el[i]) + nh * H_MASS
            self._mw = total
        return self._mw

    def rigid_bond_and_ring_counts(self) -> tuple:
        """(double + triple bonds, rings) for the Lipinskiness score; an aromatic ring counts its Kekule double bonds."""
        multiple = sum(1 for i, nbrs in enumerate(self.nbrs) for j, b in nbrs if i < j and b in (2, 3))
        aromatic = sum(1 for i, nbrs in enumerate(self.nbrs) for j, b in nbrs if i < j and b == BOND_AROMATIC)
        return multiple + aromatic // 2, len(self.rings)

    def atom_counts(self) -> tuple:
        symbols = [element_of(e).upper() for e in self.el]
        return symbols.count("C"), symbols.count("N"), symbols.count("O")

    def to_smiles(self) -> str:
        if self._smiles is None:
            self._smiles = self._build_smiles()
        return self._smiles

    def _build_smiles(self) -> str:
        mol = Chem.RWMol()
        for i in range(len(self.el)):
            atom = Chem.Atom(element_of(self.el[i]))
            atom.SetIsAromatic(self.el[i].islower())
            atom.SetFormalCharge(self.charge[i])
            nh = self.MODEL.hfill.get(self._key(i))
            if nh is not None:
                atom.SetNumExplicitHs(nh)
                atom.SetNoImplicit(True)
            mol.AddAtom(atom)
        for i, neighbours in enumerate(self.nbrs):
            for j, order in neighbours:
                if i < j:
                    mol.AddBond(i, j, _BOND_TYPES[order])
                    if order == BOND_AROMATIC:
                        mol.GetBondBetweenAtoms(i, j).SetIsAromatic(True)
        try:
            Chem.SanitizeMol(mol)
            return Chem.MolToSmiles(mol)
        except Exception:               # a guard: the rules are meant to make this impossible
            return ""
