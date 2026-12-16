"""Playouts in lockstep: many playouts advance one move at a time TOGETHER, so a learned policy is called once per move step for all
of them (one network batch of up to `count` states) instead of once per move of every playout.

Every playout draws its moves from  p = (1 - epsilon) softmax(beta + correction) + epsilon softmax(beta)  with beta = heuristic_weight x
log prior and `correction` from `corrections(states, codes)`: a function that gets the states that have a choice (>= 2 legal moves) and
their move keys (`state.policy_codes`) and returns one array of logit corrections per state, in legal-move order. Forced moves are
played without a call. The random draws come from one `rng`, state by state in a fixed order, so a seeded run is reproducible
(the network's own float noise aside). The log-probabilities of every played sequence under the sampling policy and under the prior
are accumulated as the moves are drawn (what the buffer stores as `logp` / `logp0`).
"""

import math

from search.base import new_state
from search.policy import softmax


class Playout:
    """One playout in progress / finished: the state, the log-probabilities of its moves and the entropy of its choices."""
    __slots__ = ("state", "logp", "logp0", "entropy", "choices")

    def __init__(self, state):
        self.state = state
        self.logp = self.logp0 = self.entropy = 0.0
        self.choices = 0

    def mean_entropy(self):
        return self.entropy / self.choices if self.choices else 0.0


def lockstep_playouts(count, corrections, heuristic_weight, epsilon, rng):
    """`count` playouts from the generator's start state, advanced together; returns those that ended in a terminal state
    (a dead end is dropped, as in `search.policy.sample_playout`)."""
    plays = [Playout(new_state()) for _ in range(count)]
    active = plays
    while active:
        waiting, following = [], []
        for play in active:
            state = play.state
            if state.terminal():
                continue
            moves = state.legal_moves()
            if not moves:
                continue
            if len(moves) == 1:
                state.play(moves[0])
                following.append(play)
                continue
            beta = [heuristic_weight * x for x in state.move_log_priors()] if heuristic_weight else [0.0] * len(moves)
            waiting.append((play, moves, state.policy_codes(moves), beta))
        if waiting:
            shifts = corrections([w[0].state for w in waiting], [w[2] for w in waiting])
            for (play, moves, _, beta), shift in zip(waiting, shifts):
                _draw(play, moves, beta, [float(x) for x in shift], epsilon, rng)
                following.append(play)
        active = following
    return [play for play in plays if play.state.terminal()]


def _draw(play, moves, beta, shift, epsilon, rng):
    """Draw and play one move of `play` from the policy; update its log-probabilities and entropy."""
    p0 = softmax(beta)
    p = softmax([b + s for b, s in zip(beta, shift)])
    if epsilon and any(shift):
        p = [(1.0 - epsilon) * a + epsilon * b for a, b in zip(p, p0)]
    play.entropy -= sum(x * math.log(x) for x in p if x > 0.0)
    play.choices += 1
    u, acc, chosen = rng.random(), 0.0, len(p) - 1
    for i, x in enumerate(p):
        acc += x
        if u < acc:
            chosen = i
            break
    play.logp += math.log(max(p[chosen], 1e-300))
    play.logp0 += math.log(max(p0[chosen], 1e-300))
    play.state.play(moves[chosen])
