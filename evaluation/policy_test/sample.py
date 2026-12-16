"""Scale the fitted policies to KL budgets, sample molecules from every arm, save them."""
import json, math, pickle, random, sys, dataclasses, numpy as np
sys.path.insert(0, "/home/raph/dsmc")
D = "/tmp/claude-1000/s/330552616342/scratchpad/ptest/"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400

from settings.config import Config, find_config
from search.base import setup_process, new_state
from search.policy import Policy, sample_playout, softmax
from utils.smiles_utils import get_valid_smiles
from learning.buffer import canonical
from rdkit import Chem

cfg = Config.from_yaml(find_config("campaign_graph"))
setup_process(cfg)
hw = cfg.heuristic_weight
gcfg = dataclasses.replace(cfg.gnrpa, epsilon=0.0)
policies = pickle.load(open(D + "policies.pkl", "rb"))
replays = pickle.load(open(D + "replays.pkl", "rb"))
rng0 = random.Random(0)
steps = [st for _, ev in replays.values() for st in ev if len(st[0]) > 1]
steps = rng0.sample(steps, 4000)

def scaled(tables, s):
    return Policy(tuple({k: s * v for k, v in t.items()} for t in tables))

def kl_steps(policy, steps):
    tot = 0.0
    for codes, beta, _ in steps:
        p0 = softmax(beta); p = softmax([b + x for b, x in zip(beta, policy.shifts(codes))])
        tot += sum(a * math.log(a / b) for a, b in zip(p, p0) if a > 0)
    return tot / len(steps)

def at_budget(tables, budget):
    lo, hi = 0.0, 1.5
    if kl_steps(scaled(tables, hi), steps) < budget: return hi
    for _ in range(14):
        mid = (lo + hi) / 2
        if kl_steps(scaled(tables, mid), steps) < budget: lo = mid
        else: hi = mid
    return lo

for k, t in policies.items(): print(k, "KL at scale 1:", round(kl_steps(scaled(t, 1.0), steps), 3))
ARMS = [("control", None, 0), ("adv_0.02", "adv", 0.02), ("adv_0.06", "adv", 0.06), ("adv_0.15", "adv", 0.15), ("adv_0.40", "adv", 0.40),
        ("raw_0.06", "raw", 0.06), ("elite_0.06", "elite", 0.06)]
out = {}
for name, kind, budget in ARMS:
    if kind is None:
        policy, scale = Policy(), 0.0
    else:
        scale = at_budget(policies[kind], budget)
        policy = scaled(policies[kind], scale)
    rng = random.Random(1234)
    found, klsum, nsteps, ent = {}, 0.0, 0, []
    tries = 0
    while len(found) < N and tries < 3 * N:
        tries += 1
        state = new_state()
        st, e = sample_playout(state, policy, gcfg, hw, rng)
        smi = get_valid_smiles(state) if state.terminal() else None
        c = canonical(smi) if smi else None
        if c and c not in found:
            found[c] = None
            ent.append(e)
            for codes, beta, _ in st:
                if len(codes) > 1:
                    p0 = softmax(beta); p = softmax([b + x for b, x in zip(beta, policy.shifts(codes))])
                    klsum += sum(a * math.log(a / b) for a, b in zip(p, p0) if a > 0); nsteps += 1
    ha = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in found]
    out[name] = {"smiles": list(found), "scale": scale, "kl_onpolicy": klsum / max(nsteps, 1), "entropy": float(np.mean(ent))}
    print(f"{name:11s} scale {scale:.2f} on-policy KL {klsum / max(nsteps, 1):.3f} entropy {np.mean(ent):.2f} heavy atoms {np.mean(ha):.1f} (n={len(found)})", flush=True)
json.dump(out, open(D + "arms.json", "w"))
