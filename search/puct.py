"""PUCT tree search with a policy/value network and a leaf evaluator (algorithm: puct).

One search grows one tree from the start state. A simulation walks down by the PUCT rule, creates ONE new node, values it and
backs the value up:

    child score = Q_hat(child) + c_puct x P(child) x sqrt(N_parent) / (1 + N_child)

    P        softmax(beta + correction) mixed with the prior's own softmax(beta) by `epsilon`: beta = heuristic_weight x log prior of the
             generator, correction = the policy head of the network (0 without a network); noise on the root only
    Q_hat    (1 - w) x mean + w x max of the values backed up through the child (single-player: the best molecule counts), both
             scaled to [0, 1] by the smallest and largest value seen in this tree; an unvisited child gets its parent's Q_hat - fpu
    value    of a new leaf: the leaf evaluator (`puct.scorer`, usually the product surrogate x SA x QED) on a molecule the leaf is
             rolled out to, mixed with the network's value head: (1 - value_mix) x reward + value_mix x v_net. A finished leaf
             is evaluated directly. The rollout follows the network's policy (`rollout: net`), the prior (`prior`) or is skipped
             (`none`: the network's value only).

`batch` simulations are selected together (each adds `virtual_loss` visits on its path, so they spread over the tree), then the
leaves are expanded, rolled out and scored in ONE batch each: one network call for the priors, one per rollout step, one call of
the (batch) leaf evaluator. The result is the best molecule any leaf produced, as in the other searches; `harvest` keeps the best
distinct ones. With `net.use` the most visited nodes are recorded as training samples (policy target = the visit counts of the
children, value target = the best reward found below the node), which the campaign trains the network on.
"""

import dataclasses
import logging
import math
import random
import time
from typing import Any, Optional

import numpy as np

from scoring.base import BATCH
from scoring.product import ProductScorer
from search.base import Search, playout, register_search
from search.policy import encode_sequence

logger = logging.getLogger(__name__)


class Node:
    """A state of the tree and what the simulations through it found."""
    __slots__ = ("state", "terminal", "moves", "beta", "prior", "search_prior", "children", "expanded", "pending", "vloss",
                 "n", "total", "best", "true_n", "true_sum", "best_true", "best_vec")

    def __init__(self, state):
        self.state = state
        self.terminal = state.terminal()
        self.moves = self.beta = self.prior = self.search_prior = None
        self.children = {}
        self.expanded = self.pending = False
        self.vloss = 0
        self.n, self.total, self.best = 0, 0.0, -math.inf
        self.true_n, self.true_sum, self.best_true, self.best_vec = 0, None, -math.inf, None


@dataclasses.dataclass
class Tree:
    root: Any
    simulations: int = 0
    low: float = math.inf                      # smallest and largest value backed up in this tree (they scale Q)
    high: float = -math.inf


@dataclasses.dataclass
class Episode:
    """AlphaZero self-play (puct.play: episode): the tree whose root is the current position, and what the positions already played
    recorded (their training samples are finished when the outcome is known)."""
    tree: Any
    moves: int = 0                             # moves played so far
    records: list = dataclasses.field(default_factory=list)


def _softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    e = np.exp(logits - logits.max())
    return e / e.sum()


@register_search
class PUCT(Search):

    algorithm = "puct"
    _checkpoint_suffix = "puct_checkpoint"
    _checkpoint_log_label = "PUCT"

    def __init__(self, config, ctx, job_name, cache=None, scorers=None):
        super().__init__(config, ctx, job_name, cache, scorers)
        self.cfg, self.net_cfg = config.puct, config.net
        self.scorer = self._scorer(self.cfg.scorer)
        self.hw = config.heuristic_weight
        self.harvest = config.harvest
        self.harvested, self.harvested_moves = {}, {}
        self.best = None                       # (utility, state) of the best finished molecule
        self.memo = {}                         # SMILES -> (utility, value vector) or None (failed)
        self.reward_sum, self.reward_n = 0.0, 0                # finished molecules scored so far: their mean is the value of an unfinished leaf without a network
        self.samples = []                      # recorded nodes (net.use)
        self.search_id = f"{random.getrandbits(48):012x}"     # from the seeded stream: the validation split of the network is reproducible
        self.net, self.net_version = None, None
        if config.net.use:
            from learning.netpolicy import load_net
            self.net, self.net_version = load_net(config)
        self.rollout = self.cfg.rollout
        if self.rollout == "net" and self.net is None:
            self.rollout = "prior"             # no network yet (the first round): the prior's own rollouts
        if self.rollout == "none" and self.net is None:                # the first round of a pure AlphaZero run: nothing to read values from
            logger.info("puct: rollout none and no stored network: an unfinished leaf is valued with the mean reward of the finished leaves "
                        "seen so far (neutral about stopping; the prior decides)")
        self.mix = self.cfg.value_mix if self.net is not None and self.rollout != "none" else (1.0 if self.rollout == "none" else 0.0)
        self.stats = {"simulations": 0, "expansions": 0, "rollouts": 0, "failures": 0, "collisions": 0, "net_calls": 0, "max_depth": 0, "decisions": 0, "episode_moves": 0}
        self.start = self._root = None
        self.buckets = self.net.arch["hash_buckets"] if self.net is not None else self.net_cfg.hash_buckets

    # ---------------------------------------------------------------- checkpoint
    def _search_payload(self):
        return {"harvested": self.harvested, "harvested_moves": self.harvested_moves, "stats": self.stats, "best": self.best,
                "memo": self.memo, "reward_sum": self.reward_sum, "reward_n": self.reward_n}

    def _restore_search(self, data):
        self.harvested = data.get("harvested", {})
        self.harvested_moves = data.get("harvested_moves", {})
        self.stats = data.get("stats", self.stats)
        self.best = data.get("best")
        self.memo = data.get("memo", {})
        self.reward_sum, self.reward_n = data.get("reward_sum", 0.0), data.get("reward_n", 0)

    def _checkpoint_log_lines(self, stack):
        return [f"Simulations so far: {self.stats['simulations']}"]

    # ------------------------------------------------------------------ results
    def harvest_list(self):
        """[(smiles, utility)] of the harvested molecules, best first."""
        return sorted(self.harvested.items(), key=lambda item: -item[1])

    def harvest_sequences(self):
        """{smiles: moves} of the harvested molecules (`search.policy.encode_sequence` form)."""
        return {smiles: self.harvested_moves[smiles] for smiles in self.harvested if smiles in self.harvested_moves}

    def summary(self):
        return {**self.stats, "net_version": self.net_version, "rollout": self.rollout, "samples": len(self.samples)}

    def _harvest(self, state, smiles, utility):
        if smiles in self.harvested:
            return
        self.harvested[smiles] = utility
        self.harvested_moves[smiles] = encode_sequence(state.seq)
        if len(self.harvested) > self.harvest:
            worst = min(self.harvested, key=self.harvested.get)
            del self.harvested[worst]
            self.harvested_moves.pop(worst, None)

    # ------------------------------------------------------------------ main loop
    def _search(self, start_state, stack):
        self.start = start_state.clone()
        if self.cfg.play == "episode":
            return self._play_episode(stack)
        tree = stack[0] if stack else Tree(Node(self.start.clone()))
        stack = [tree]
        self._root = tree.root
        self._simulate(tree, stack, self.cfg.simulations)
        if self.net_cfg.use and self.cfg.record_nodes:
            self._record(tree)
        if self.best is None:
            logger.warning("PUCT: no molecule was scored successfully; returning a plain playout")
            return playout(self.start.clone(), self.hw)
        return self.best[1]

    def _simulate(self, tree, stack, goal):
        """Run simulations until the tree has had `goal` of them (or the time is up)."""
        while tree.simulations < goal and not self._timed_out():
            self._checkpoint_if_needed(stack)
            self._step(tree, goal)

    def _step(self, tree, goal=None):
        """Select up to `batch` leaves (virtual loss spreads them), evaluate them together, back the values up."""
        cfg, leaves = self.cfg, []
        want = min(cfg.batch, (cfg.simulations if goal is None else goal) - tree.simulations)
        while len(leaves) < want:
            path = self._select(tree)
            if path[-1].pending:                       # the same unexpanded node twice: evaluate what we have
                self.stats["collisions"] += 1
                break
            path[-1].pending = True
            for node in path:
                node.vloss += cfg.virtual_loss
            leaves.append(path)
        results = self._evaluate([path[-1] for path in leaves])
        for path, (value, true) in zip(leaves, results):
            leaf = path[-1]
            leaf.pending = False
            self._backup(tree, path, value, true)
            self.stats["max_depth"] = max(self.stats["max_depth"], len(path) - 1)
        tree.simulations += len(leaves)
        self.stats["simulations"] = tree.simulations

    # ------------------------------------------------------------------ selection
    def _select(self, tree):
        """The path from the root to the leaf the PUCT rule reaches: an unexpanded node, a finished state, or a NEW child."""
        node, path = tree.root, [tree.root]
        while node.expanded and not node.terminal:
            i = self._best_edge(node, tree)
            child = node.children.get(i)
            if child is None:
                state = node.state.clone()
                state.play(node.moves[i])
                child = node.children[i] = Node(state)
                path.append(child)
                return path
            path.append(child)
            node = child
        return path

    def _q(self, node, tree):
        """The normalised Q of a visited node (None when it has no value yet)."""
        if node.n == 0:
            return None
        mean = node.total / (node.n + node.vloss)
        w = self.cfg.backup_max_weight
        value = (1.0 - w) * mean + w * node.best
        return (value - tree.low) / (tree.high - tree.low) if tree.high > tree.low else 0.5

    def _best_edge(self, node, tree):
        cfg = self.cfg
        parent_q = self._q(node, tree)
        fpu = max(0.0, (0.5 if parent_q is None else parent_q) - cfg.fpu_reduction)
        scale = cfg.c_puct * math.sqrt(node.n + node.vloss + 1)
        # `_q` inlined for the children (the hot loop of a search: a node can have over a hundred moves)
        w, low, high = cfg.backup_max_weight, tree.low, tree.high
        span = high - low
        children = node.children
        best, best_score, best_p = 0, None, None
        for i, p in enumerate(node.search_prior):
            child = children.get(i)
            if child is None or child.n == 0:
                q, visits = fpu, (0 if child is None else child.vloss)
            else:
                visits = child.n + child.vloss
                value = (1.0 - w) * (child.total / visits) + w * child.best
                q = (value - low) / span if high > low else 0.5
            score = q + scale * p / (1 + visits)
            if best_score is None or score > best_score or (score == best_score and p > best_p):
                best, best_score, best_p = i, score, p
        return best

    # ------------------------------------------------------------------ evaluation
    def _priors(self, beta, correction):
        """P = (1 - epsilon) softmax(beta + correction) + epsilon softmax(beta) (the second part only matters with a network)."""
        p = _softmax(beta + correction)
        if self.net is not None and self.cfg.epsilon:
            p = (1.0 - self.cfg.epsilon) * p + self.cfg.epsilon * _softmax(beta)
        return p

    def _net_eval(self, states):
        """(moves, codes-ids per state; corrections; values) of the network for `states` (all non-finished, with moves)."""
        from learning.netpolicy import move_ids

        ids = [move_ids(s.policy_codes(s.legal_moves()), self.buckets) for s in states]
        self.stats["net_calls"] += 1
        return self.net.infer(states, ids)

    def _expand(self, nodes):
        """Give `nodes` their moves and priors (one network call for all of them). Returns the network's value vectors (or None)."""
        for node in nodes:
            node.moves = node.state.legal_moves()
        dead = [n for n in nodes if not n.moves]
        for node in dead:
            node.terminal = True                          # no legal move and not finished: worthless, never expanded
        live = [n for n in nodes if n.moves]
        values = {}
        corrections = [np.zeros(len(n.moves)) for n in live]
        if live and self.net is not None:
            corrections, matrix = self._net_eval([n.state for n in live])
            values = {id(n): matrix[k] for k, n in enumerate(live)}
        for node, correction in zip(live, corrections):
            node.beta = np.array([self.hw * x for x in node.state.move_log_priors()], dtype=np.float64) if self.hw else np.zeros(len(node.moves))
            node.prior = self._priors(node.beta, correction)
            node.search_prior = node.prior
            node.expanded = True
            self.stats["expansions"] += 1
            if node is self._root:
                self._noisy_root(node)
        return values

    def _noisy_root(self, node):
        """Dirichlet noise on the root's priors (once, when the root is expanded)."""
        cfg = self.cfg
        if cfg.root_noise and len(node.prior) > 1:
            noise = np.array([random.gammavariate(cfg.root_noise_alpha, 1.0) for _ in node.prior])
            node.search_prior = (1.0 - cfg.root_noise) * node.prior + cfg.root_noise * noise / noise.sum()

    def _rollouts(self, states):
        """The finished states the `states` (clones, played in place) are rolled out to; None for one that hit a dead end."""
        if self.rollout == "prior":
            for state in states:
                playout(state, self.hw)
        else:
            self._rollout_net(states)
        self.stats["rollouts"] += len(states)
        return [s if s.terminal() else None for s in states]

    def _rollout_net(self, states):
        """All the rollouts together, one network call per step (the states that still have a choice)."""
        from learning.netpolicy import move_ids

        live = [s for s in states if not s.terminal()]
        while live:
            choosing, rest = [], []
            for state in live:
                moves = state.legal_moves()
                if not moves:
                    continue                               # a dead end: dropped, not terminal
                if len(moves) == 1:
                    state.play(moves[0])
                    if not state.terminal():
                        rest.append(state)
                else:
                    choosing.append(state)
            if choosing:
                ids = [move_ids(s.policy_codes(s.legal_moves()), self.buckets) for s in choosing]
                self.stats["net_calls"] += 1
                corrections, _ = self.net.infer(choosing, ids)
                for state, correction in zip(choosing, corrections):
                    beta = np.array([self.hw * x for x in state.move_log_priors()]) if self.hw else np.zeros(len(correction))
                    p = self._priors(beta, correction)
                    u, acc, pick = random.random(), 0.0, len(p) - 1
                    for k, x in enumerate(p):
                        acc += x
                        if u < acc:
                            pick = k
                            break
                    state.play(state.legal_moves()[pick])
                    if not state.terminal():
                        rest.append(state)
            live = rest

    def _mean_reward(self):
        return self.reward_sum / self.reward_n if self.reward_n else 0.0

    def _evaluate_states(self, states):
        """[(utility, value vector) or None] of finished states (None = the scorer failed): the leaf evaluator on all the new
        molecules at once. The value vector is [product, factor of each component] for a `product`, else [utility]."""
        smiles = [s.to_smiles() for s in states]
        todo, seen = [], set()
        for state, s in zip(states, smiles):
            if s not in self.memo and s not in seen:
                seen.add(s)
                todo.append((s, state))
        if todo:
            start = time.perf_counter()
            fresh = [state for _, state in todo]
            if isinstance(self.scorer, ProductScorer):
                factors = self.scorer.factors_many(fresh)
                for (s, _), row in zip(todo, factors):
                    reward = self.scorer.combine(row)
                    self.memo[s] = None if self.scorer.is_failure(reward) else (reward, np.concatenate([[reward], row]))
            else:
                raws = (self.cache.score_many(self.scorer, fresh) if self.scorer.kind == BATCH
                        else [self._score(self.scorer, state) for state in fresh])
                for (s, _), raw in zip(todo, raws):
                    self.memo[s] = None if self.scorer.is_failure(raw) else (self.scorer.utility(raw), np.array([self.scorer.utility(raw)]))
            self._trace("timing", f"{self.scorer.name}_batch{len(todo)} {time.perf_counter() - start}")
            for s, _ in todo:
                if self.memo[s] is not None:
                    self.reward_sum += self.memo[s][0]
                    self.reward_n += 1
        return [self.memo[s] for s in smiles]

    def _evaluate(self, leaves):
        """[(value to back up, true evaluation or None)] of the leaf nodes (`true` = (utility, vector) of a real scored molecule)."""
        new = [n for n in leaves if not n.terminal and not n.expanded]
        values = self._expand(new) if new else {}
        finished, owners = [], []                           # states to score and what each belongs to
        for k, node in enumerate(leaves):
            if node.terminal:
                if node.state.terminal():
                    finished.append(node.state)
                    owners.append(k)
            elif self.rollout != "none":
                finished.append(node.state.clone())
                owners.append(k)
        rolled = [s for s, k in zip(finished, owners) if not leaves[k].terminal]
        if rolled:
            done = iter(self._rollouts(rolled))
            finished = [next(done) if not leaves[k].terminal else s for s, k in zip(finished, owners)]
        scoring = [(s, k) for s, k in zip(finished, owners) if s is not None]
        evaluations = self._evaluate_states([s for s, _ in scoring]) if scoring else []
        result = {}
        for (state, k), evaluation in zip(scoring, evaluations):
            result[k] = evaluation
            if evaluation is None:
                self.stats["failures"] += 1
                continue
            utility, _ = evaluation
            smiles = state.to_smiles()
            if self.harvest:
                self._harvest(state, smiles, utility)
            if self.best is None or utility > self.best[0]:
                self.best = (utility, state)
        out = []
        for k, node in enumerate(leaves):
            true = result.get(k)
            if node.terminal:
                out.append((true[0] if true else 0.0, true))        # a finished molecule: its reward; a failure or a dead end: worthless
                continue
            v_net = values[id(node)][0] if id(node) in values else (self._mean_reward() if self.rollout == "none" else None)
            reward = true[0] if true else (0.0 if self.rollout != "none" else None)
            if self.rollout == "none" or v_net is None:
                value = v_net if v_net is not None else reward
            else:
                value = (1.0 - self.mix) * reward + self.mix * v_net
            out.append((value, true))
        return out

    # ------------------------------------------------------------------ backup
    def _backup(self, tree, path, value, true):
        cfg = self.cfg
        tree.low, tree.high = min(tree.low, value), max(tree.high, value)
        for node in path:
            node.vloss -= cfg.virtual_loss
            node.n += 1
            node.total += value
            node.best = max(node.best, value)
            if true is not None:
                utility, vector = true
                node.true_n += 1
                node.true_sum = vector.copy() if node.true_sum is None else node.true_sum + vector
                if utility > node.best_true:
                    node.best_true, node.best_vec = utility, vector

    # ------------------------------------------------------------------ AlphaZero self-play
    def _child(self, node, i):
        child = node.children.get(i)
        if child is None:
            state = node.state.clone()
            state.play(node.moves[i])
            child = node.children[i] = Node(state)
        return child

    def _draw(self, visits, moves_played):
        """The index of the move played: probability visits ** (1 / T) (T = `temperature` for the first `temperature_moves` moves,
        then `temperature_late`; T = 0: the most visited, ties broken at random)."""
        cfg = self.cfg
        t = cfg.temperature if moves_played < cfg.temperature_moves else cfg.temperature_late
        if t <= 1e-6:
            best = np.flatnonzero(visits == visits.max())
            return int(best[int(len(best) * random.random())])
        weights = visits ** (1.0 / t)
        weights /= weights.sum()
        u, acc = random.random(), 0.0
        for i, w in enumerate(weights):
            acc += w
            if u < acc:
                return i
        return len(weights) - 1

    def _play_episode(self, stack):
        """Build one molecule move by move. At every position with a choice: `simulations` more simulations (the tree below the move
        played last time is kept; the root gets fresh Dirichlet noise), then a move drawn from the visit counts. The result is the final
        molecule; its reward is the outcome every recorded position learns (`net.value_target: outcome`)."""
        episode = stack[0] if stack else Episode(Tree(Node(self.start.clone())))
        stack = [episode]
        tree = episode.tree
        while True:
            root = tree.root
            self._root = root
            if root.terminal:
                break
            moves = root.moves if root.moves is not None else root.state.legal_moves()
            if not moves:
                break                                              # a dead end: the guard below finishes the molecule
            if len(moves) == 1:                                    # nothing to decide (no search, no sample)
                root.moves = moves
                tree.root = self._child(root, 0) if root.expanded else Node(self._played(root.state, moves[0]))
                episode.moves += 1
                continue
            if root.expanded:
                self._noisy_root(root)
            self._simulate(tree, stack, tree.simulations + self.cfg.simulations)
            if not root.expanded:                                  # the time ran out before the root was even expanded
                break
            visits = np.array([root.children[i].n if i in root.children else 0 for i in range(len(root.moves))], dtype=np.float64)
            if visits.sum() == 0:
                break
            self.stats["decisions"] += 1
            if self.net_cfg.use:
                episode.records.append(self._decision_record(root, visits))
            tree.root = self._child(root, self._draw(visits, episode.moves))
            episode.moves += 1
            self._checkpoint_if_needed(stack)
        state = tree.root.state
        if not state.terminal():                                   # out of time or a dead end: the prior finishes the molecule
            logger.info("puct: episode cut after %d moves, finished with the prior", episode.moves)
            state = playout(state.clone(), self.hw)
        outcome = self._finish_episode(state, episode)
        self.stats["episode_moves"] = episode.moves
        return state

    @staticmethod
    def _played(state, move):
        state = state.clone()
        state.play(move)
        return state

    def _finish_episode(self, state, episode):
        """Score the final molecule (it counts as a finished leaf: best / harvest) and complete the recorded positions with its reward."""
        from learning.netpolicy import make_sample

        evaluation = self._evaluate_states([state])[0] if state.terminal() else None
        if evaluation is None:
            self.stats["failures"] += 1
        else:
            utility, _ = evaluation
            if self.harvest:
                self._harvest(state, state.to_smiles(), utility)
            if self.best is None or utility > self.best[0]:
                self.best = (utility, state)
        outcome = evaluation[1] if evaluation is not None else None
        if self.net_cfg.use and self.net_cfg.outcome == "oracle":
            self._record_for_oracle(state, episode)
        elif self.net_cfg.use and outcome is not None:
            for r in self._subset(episode.records):
                self.samples.append(make_sample(r["state"], r["codes"], r["beta"], r["target"], r["v_best"] if r["v_best"] is not None else outcome,
                                                r["v_mean"] if r["v_mean"] is not None else outcome, r["visits"], self.search_id, self.buckets,
                                                v_out=outcome))
        return outcome

    def _subset(self, records):
        """At most `record_nodes` of the episode's positions, chosen at random so that every phase of the molecule is represented."""
        if len(records) > self.cfg.record_nodes:
            return [records[i] for i in sorted(random.sample(range(len(records)), self.cfg.record_nodes))] if self.cfg.record_nodes else []
        return records

    def _record_for_oracle(self, state, episode):
        """`net.outcome: oracle`: the positions of the episode and its finished state are recorded WITHOUT an outcome, naming the final
        molecule; the campaign attaches the oracle label of that molecule when it has one (`learning.netpolicy.attach_outcomes`)."""
        from learning.netpolicy import head_names, make_sample, terminal_sample

        if not state.terminal():
            return
        from learning.buffer import canonical

        final = canonical(state.to_smiles())
        if final is None:
            return
        heads = len(head_names(self.config))
        nan = np.full(heads, np.nan)
        for r in self._subset(episode.records):
            self.samples.append(make_sample(r["state"], r["codes"], r["beta"], r["target"], nan, nan, r["visits"], self.search_id,
                                            self.buckets, v_out=nan, final=final))
        self.samples.append(terminal_sample(state.clone(), final, self.search_id, heads, self.buckets))

    def _decision_record(self, root, visits):
        """What the position `root` teaches once the episode ends: its legal moves' keys, the visit-count policy target and the
        tree's own value estimates (the outcome is added at the end)."""
        target = visits ** (1.0 / self.cfg.target_temperature)
        return {"state": root.state, "codes": root.state.policy_codes(root.moves), "beta": root.beta, "target": target / target.sum(),
                "visits": root.n, "v_best": root.best_vec, "v_mean": root.true_sum / root.true_n if root.true_n else None}

    # ------------------------------------------------------------------ training samples
    def _record(self, tree):
        """The most visited nodes of the tree as network training samples (see learning.netpolicy.make_sample)."""
        from learning.netpolicy import make_sample

        nodes, stack = [], [tree.root]
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            if (node.expanded and not node.terminal and node.moves and len(node.moves) >= 2 and node.n >= self.cfg.record_min_visits
                    and node.true_n > 0 and node.children):
                nodes.append(node)
        nodes.sort(key=lambda n: -n.n)
        power = 1.0 / self.cfg.target_temperature
        for node in nodes[:self.cfg.record_nodes]:
            visits = np.array([node.children[i].n if i in node.children else 0 for i in range(len(node.moves))], dtype=np.float64)
            if visits.sum() == 0:
                continue
            target = visits ** power
            target /= target.sum()
            codes = node.state.policy_codes(node.moves)
            self.samples.append(make_sample(node.state, codes, node.beta, target, node.best_vec, node.true_sum / node.true_n, node.n,
                                            self.search_id, self.buckets))
