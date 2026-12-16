"""One arm of the shape-table test: fit (same labels, same KL budget), sample 400 distinct molecules, save.
usage: arm.py name cachedir features|none tables(3|4) kl"""
import dataclasses, json, math, os, pickle, random, sys, numpy as np
sys.path.insert(0, "/home/raph/dsmc")
D = "/tmp/claude-1000/s/330552616342/scratchpad/uni/"
name, cache, feats, ntab, budget = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
N = 400
from settings.config import Config, find_config
from search.base import setup_process, new_state
from search.policy import Policy, sample_playout, softmax
from graphgame.config import GraphGameConfig
from learning import policy_fit as pf
from learning.trainer import is_holdout
from learning.buffer import canonical
from utils.smiles_utils import get_valid_smiles
from rdkit import Chem

feats = [] if feats == "none" else feats.split(",")
cfg = Config.from_yaml(find_config("campaign_graph"))
cfg.graph = GraphGameConfig(**{**dataclasses.asdict(cfg.graph), "shape_features": feats})
setup_process(cfg)
hw, settings = 0.0, cfg.policy      # uniform base: the tables start from equal probabilities
gcfg = dataclasses.replace(cfg.gnrpa, epsilon=0.0)
rng = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 1234)

if budget > 0:
    data = pickle.load(open(D + "uni_seqs.pkl", "rb"))
    smiles = sorted(data)
    os.makedirs(D + cache, exist_ok=True)
    rep = pf.Replays(D + cache, pf.generator_digest(cfg))
    recs = [rep.get(s, data[s][1]) for s in smiles]
    ok = [i for i, r in enumerate(recs) if r is not None and len(r[2])]
    smiles = [smiles[i] for i in ok]; recs = [recs[i] for i in ok]
    rep.save()
    reward = np.array([data[s][0] for s in smiles])
    adv = pf.advantages(reward, pf._heavy_atoms(smiles), settings.size_window, settings.max_advantage)
    held = np.array([is_holdout(s, settings.holdout_fraction) for s in smiles])
    def steps_of(mask):
        s = pf.Steps([recs[i] for i in np.where(mask)[0]], adv[mask], hw)
        s.ids = s.ids[:, :ntab]
        return s
    tables = [len(rep.keys[t]) for t in range(ntab)]
    _, it, zero, best = pf.fit_weights(steps_of(~held), steps_of(held), tables, settings)
    allsteps = steps_of(np.ones(len(smiles), bool))
    w = [np.zeros(n) for n in tables]
    for _ in range(it):
        pf._newton(allsteps, w, settings.l2, settings.max_weight, tables)
    scale = pf.scale_to_budget(allsteps, w, budget)
    policy = Policy(tuple({rep.keys[t][i]: float(scale * w[t][i]) for i in np.nonzero(w[t])[0]} for t in range(ntab)))
    print(f"{name}: fit iterations {it}, holdout gain {best - zero:.1f}, scale {scale:.2f}, buffer KL {allsteps.kl(w, scale):.3f}, entries {len(policy)}", flush=True)
else:
    policy, scale = Policy(), 0.0

found, klsum, nsteps, ent, tries = {}, 0.0, 0, [], 0
while len(found) < N and tries < 3 * N:
    tries += 1
    state = new_state()
    st, e = sample_playout(state, policy, gcfg, hw, rng)
    smi = get_valid_smiles(state) if state.terminal() else None
    c = canonical(smi) if smi else None
    if c and c not in found:
        found[c] = None; ent.append(e)
        for codes, beta, _ in st:
            if len(codes) > 1:
                p0 = softmax(beta); p = softmax([b + x for b, x in zip(beta, policy.shifts(codes))])
                klsum += sum(a * math.log(a / b) for a, b in zip(p, p0) if a > 0); nsteps += 1
ha = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in found]
out = {"smiles": list(found), "scale": scale, "kl_onpolicy": klsum / max(nsteps, 1), "entropy": float(np.mean(ent))}
print(f"{name}: on-policy KL {out['kl_onpolicy']:.3f} entropy {out['entropy']:.2f} heavy atoms {np.mean(ha):.1f} (n={len(found)})", flush=True)
json.dump(out, open(D + f"arm_{name}.json", "w"))
