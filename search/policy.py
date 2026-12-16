"""The adaptive playout policy of GNRPA (search/gnrpa.py).

A playout draws every move from  p = softmax(beta + shift),  where

  beta_m   = heuristic_weight x log prior(m)      the generator's own playout prior (n-gram table / graph prior): fixed
  shift_m  = w_global[g_m] + w_coarse[c_m] + w_full[f_m] + w_shape[s_m]     what the search has learned: four small tables

`state.policy_codes(moves)` gives every move its four keys (g, c, f, s): the move's SIGNATURE alone (global), the signature
in a coarse context (coarse), the signature in the full context (full), the kind of move with a few coarse features of the
whole molecule (shape). For the graph generator the context is the focus atom's environment (see graphgame.prior.policy_codes):
about 130 / 1 100 / 5 700 / 200 keys met over 800 playouts (CLAUDE.md of graphgame).
All tables start at 0, so the first playouts are exactly the prior's playouts.

The policy never changes in place: `adapt` returns a new `Policy`, so a nested level can hand its policy to a child
without copying it.
"""

import math

TABLES = ("global", "coarse", "full", "shape")


def encode_sequence(moves):
    """The moves played, as JSON-able lists (a move is a namedtuple of numbers, strings and tuples of them): what the buffer
    stores so that `learning.policy_fit` can replay the molecule's construction exactly."""
    return [_listify(move) for move in moves]


def decode_sequence(data, move_class):
    """The moves back (lists become tuples again); `move_class` is the generator's namedtuple Move."""
    return [move_class(*[_tuplify(x) for x in fields]) for fields in data]


def _listify(x):
    return [_listify(y) for y in x] if isinstance(x, (tuple, list)) else x


def _tuplify(x):
    return tuple(_tuplify(y) for y in x) if isinstance(x, list) else x


def softmax(logits):
    top = max(logits)
    weights = [math.exp(x - top) for x in logits]
    total = sum(weights)
    return [w / total for w in weights]


class Policy:
    """One dictionary of learned log-weights per table, keyed like the codes of `policy_codes`. Missing key = 0."""
    __slots__ = ("w",)

    def __init__(self, tables=None):
        tables = tuple(tables) if tables is not None else ()
        self.w = tables + tuple({} for _ in range(len(TABLES) - len(tables)))     # a policy stored with fewer tables gets empty ones

    def copy(self):
        return Policy(tuple(table.copy() for table in self.w))

    def shifts(self, codes):
        """The learned log-weight of every move: the sum of its table entries."""
        wg, wc, wf, ws = self.w
        out, seen = [], {}
        for code in codes:                               # moves with equal signatures share their code object: summed once
            value = seen.get(id(code))
            if value is None:
                g, c, f, s = code
                value = seen[id(code)] = wg.get(g, 0.0) + wc.get(c, 0.0) + wf.get(f, 0.0) + ws.get(s, 0.0)
            out.append(value)
        return out

    def __len__(self):
        return sum(len(table) for table in self.w)

    def largest(self):
        """Largest |weight| of any entry (0 for an empty policy): how far the policy has moved from the prior."""
        return max((abs(v) for table in self.w for v in table.values()), default=0.0)


def sample_playout(state, policy, cfg, heuristic_weight, rng):
    """Play `state` to a terminal state with `policy`; returns (steps, mean entropy).

    steps: one (codes, beta, chosen) per move played, kept so that `adapt` can recompute the probabilities of every legal
    move without replaying the generator. Moves are drawn from  (1 - epsilon) softmax(beta + shift) + epsilon softmax(beta):
    with `epsilon` > 0 a fixed share of the probability stays on the PRIOR's playout whatever the policy has learned (the
    exploration floor). The entropy (nats) of the drawn distribution, averaged over the steps that had a choice, shows how
    much the policy has concentrated."""
    steps, entropy, choices = [], 0.0, 0
    epsilon = cfg.epsilon
    while not state.terminal():
        moves = state.legal_moves()
        if not moves:
            break
        codes = state.policy_codes(moves)
        if heuristic_weight:
            beta = [heuristic_weight * prior for prior in state.move_log_priors()]
        else:
            beta = [0.0] * len(moves)
        if len(moves) == 1:
            chosen = 0
        else:
            shift = policy.shifts(codes)
            p = softmax([b + s for b, s in zip(beta, shift)])
            if epsilon and any(shift):
                p0 = softmax(beta)
                p = [(1.0 - epsilon) * a + epsilon * b for a, b in zip(p, p0)]
            entropy -= sum(x * math.log(x) for x in p if x > 0.0)
            choices += 1
            u, acc, chosen = rng.random(), 0.0, len(p) - 1
            for i, x in enumerate(p):
                acc += x
                if u < acc:
                    chosen = i
                    break
        steps.append((codes, beta, chosen))
        state.play(moves[chosen])
    return steps, (entropy / choices if choices else 0.0)


def sequence_logprobs(steps, policy, epsilon):
    """(log p, log p0) of a played sequence: under the sampling distribution `sample_playout` used (the policy with its epsilon floor)
    and under the pure prior softmax(beta). Forced moves contribute 0. What the soft-target fit needs as importance weights."""
    logp = logp0 = 0.0
    for codes, beta, chosen in steps:
        if len(codes) < 2:
            continue
        p0 = softmax(beta)
        shift = policy.shifts(codes)
        p = softmax([b + x for b, x in zip(beta, shift)])
        if epsilon and any(shift):
            p = [(1.0 - epsilon) * a + epsilon * b for a, b in zip(p, p0)]
        logp += math.log(max(p[chosen], 1e-300))
        logp0 += math.log(max(p0[chosen], 1e-300))
    return logp, logp0


def adapt(policy, steps, cfg):
    """A new policy moved towards the sequence `steps` (GNRPA, Cazenave 2020).

    For every step, with p the probabilities of the legal moves under `policy` (beta included: that is what makes it
    GNRPA and not NRPA) and `chosen` the move of the sequence, the gradient of log p[chosen] with respect to the logit of
    move j is  [j == chosen] - p[j]:  the chosen move is raised, every legal move is lowered in proportion to its
    probability. Each table entry of a move receives  alpha x rate_table x gradient  (the rates split the step between the
    four tables). Then every touched entry is clipped to +-`clip` (a bounded distance from the
    prior), after all entries were shrunk by `decay` (a pull back towards the prior). The probabilities are those of the
    policy BEFORE the update, for all steps, as in NRPA."""
    new = policy.copy()
    if cfg.decay:
        keep = 1.0 - cfg.decay
        for table in new.w:
            for key in table:
                table[key] *= keep
    scale = [cfg.alpha * cfg.rates[name] for name in TABLES]
    used = [t for t in range(len(TABLES)) if scale[t]]               # a table with rate 0 is never touched
    touched = tuple([] for _ in TABLES)
    for codes, beta, chosen in steps:
        if len(codes) < 2:
            continue                                  # a forced move: gradient 0
        p = softmax([b + s for b, s in zip(beta, policy.shifts(codes))])
        for j, code in enumerate(codes):
            g = (1.0 if j == chosen else 0.0) - p[j]
            for t in used:
                table, key = new.w[t], code[t]
                table[key] = table.get(key, 0.0) + scale[t] * g
                touched[t].append(key)
    if cfg.clip:
        limit = cfg.clip
        for t in used:
            table = new.w[t]
            for key in set(touched[t]):
                value = table[key]
                if value > limit:
                    table[key] = limit
                elif value < -limit:
                    table[key] = -limit
    return new
