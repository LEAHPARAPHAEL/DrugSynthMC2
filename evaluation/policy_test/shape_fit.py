"""Held-out fit of the policy tables with / without the shape table, several shape feature sets. usage: fit.py name feat,feat|none"""
import dataclasses, pickle, sys, time, numpy as np
sys.path.insert(0, "/home/raph/dsmc")
from settings.config import Config, find_config
from search.base import setup_process
from graphgame.config import GraphGameConfig
from learning import policy_fit as pf

D = "/tmp/claude-1000/s/330552616342/scratchpad/shape/"
name, feats = sys.argv[1], sys.argv[2]
feats = [] if feats in ("none", "") else feats.split(",")
cfg = Config.from_yaml(find_config("campaign_graph"))
cfg.graph = GraphGameConfig(**{**dataclasses.asdict(cfg.graph), "shape_features": feats})
setup_process(cfg)
data = pickle.load(open(D + "seqs.pkl", "rb"))
smiles = sorted(data)
reward = np.array([data[s][0] for s in smiles])
rep = pf.Replays(D + f"cache_{name}", pf.generator_digest(cfg))
t = time.time()
recs = [rep.get(s, data[s][1]) for s in smiles]
ok = [i for i, r in enumerate(recs) if r is not None and len(r[2])]
print(name, "replayed", len(ok), "of", len(smiles), round(time.time() - t), "s; keys per table", [len(k) for k in rep.keys], flush=True)
smiles = [smiles[i] for i in ok]; recs = [recs[i] for i in ok]; reward = reward[ok]
heavy = pf._heavy_atoms(smiles)
adv = pf.advantages(reward, heavy, 2, 3.0)
settings = cfg.policy
hw = cfg.heuristic_weight
rng = np.random.default_rng(0)
res = {3: [], 4: []}
for rep_i in range(10):
    held = np.zeros(len(smiles), bool); held[rng.choice(len(smiles), len(smiles) // 5, replace=False)] = True
    def steps(mask, ntab):
        s = pf.Steps([recs[i] for i in np.where(mask)[0]], adv[mask], hw)
        s.ids = s.ids[:, :ntab]
        return s
    for ntab in (3, 4):
        tr, te = steps(~held, ntab), steps(held, ntab)
        tables = [int(tr.ids[:, t].max()) + 1 for t in range(ntab)]
        tables = [max(tables[t], int(te.ids[:, t].max()) + 1) for t in range(ntab)]
        _, it, zero, best = pf.fit_weights(tr, te, tables, settings)
        res[ntab].append((best - zero, it))
for ntab in (3, 4):
    g = np.array([x[0] for x in res[ntab]])
    print(f"{name}: {ntab} tables  held-out gain {g.mean():.4f} +- {g.std(ddof=1) / len(g) ** .5:.4f}  iterations {np.mean([x[1] for x in res[ntab]]):.1f}", flush=True)
d = np.array([a[0] - b[0] for a, b in zip(res[4], res[3])])
print(f"{name}: 4 minus 3  {d.mean():+.4f} +- {d.std(ddof=1) / len(d) ** .5:.4f}  (wins {int((d > 0).sum())}/10)")
