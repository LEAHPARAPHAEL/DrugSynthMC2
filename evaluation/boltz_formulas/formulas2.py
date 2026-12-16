import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
rng = np.random.default_rng(1)
S = pd.read_pickle("result/boltz_formulas/scores.pkl")
d = pd.read_csv("result/boltz_formulas/molecules.csv"); d["pop"] = d.source.str.split(":").str[0]
y = d.prob.values; gen = (d["pop"] != "benchmark").values; allm = np.ones(len(d), bool)
def sp(x, m): return spearmanr(x[m], y[m])[0]
def boot(name, m, B=1500):
    idx = np.where(m)[0]; x = S[name].values
    v = [spearmanr(x[i], y[i])[0] for i in (rng.choice(idx, len(idx)) for _ in range(B))]; return np.percentile(v, [2.5, 97.5])
def fmt(name, m):
    lo, hi = boot(name, m); return f"{sp(S[name].values, m):+.2f} [{lo:+.2f},{hi:+.2f}]"
names = {
 "GenScore alone (G)": "G genscore", "min(G,C) = consensus label": "min(G,C) [consensus]",
 "NIGHT-3-like: G x SA^1 cfg x QED^1": "G genscore x SA^1.0 cfg 3.5-6 x QED^1.0",
 "CONSENSUS-config: min(G,C) x SA^1 cfg x QED^1": "min(G,C) [consensus] x SA^1.0 cfg 3.5-6 x QED^1.0",
 "Vina-type alone (V)": "V vina", "CNN pose prob alone (P)": "P cnn_pose",
 "mean(V,C) x SA^1 strict x QED^1": "mean(V,C) x SA^1.0 strict 2-4.5 x QED^1.0",
 "mean(V,C) x SA^1 strict": "mean(V,C) x SA^1.0 strict 2-4.5",
 "mean(V,C) x SA^1 cfg x QED^1": "mean(V,C) x SA^1.0 cfg 3.5-6 x QED^1.0",
 "mean(V,C) x QED^1": "mean(V,C) x QED^1.0", "mean(V,C) alone": "mean(V,C)",
 "mean(V,P) x SA^1 strict": "mean(V,P) x SA^1.0 strict 2-4.5", "mean(V,P) x SA^1 strict x QED^0.5": "mean(V,P) x SA^1.0 strict 2-4.5 x QED^0.5",
 "mean(V,C,P) x SA^1 strict": "mean(V,C,P) x SA^1.0 strict 2-4.5", "min(G,C,V) x SA^1 strict": "min(G,C,V) x SA^1.0 strict 2-4.5",
 "G x V x SA^1 strict": "G*V x SA^1.0 strict 2-4.5", "SA strict alone": "SA strict alone", "SA x QED (strict, cfg)": "SA strict x QED",
}
print(f"{'formula':50s} {'generated 164':>22s} {'all 244':>22s}  benchmark")
R = pd.read_csv("result/boltz_formulas/formulas.csv").set_index("formula")
for lab, n in names.items():
    print(f"{lab:50s} {fmt(n, gen):>22s} {fmt(n, allm):>22s}  AUROC {R.loc[n, 'binder-vs-decoy AUROC']:.2f}")
# the matrix: binding term x modifier, Spearman on generated 164
mods = ["", " x QED^1.0", " x SA^1.0 cfg 3.5-6", " x SA^1.0 cfg 3.5-6 x QED^1.0", " x SA^1.0 strict 2-4.5", " x SA^1.0 strict 2-4.5 x QED^0.5", " x SA^1.0 strict 2-4.5 x QED^1.0", " x SA^2.0 strict 2-4.5"]
head = ["none", "QED", "SAcfg", "SAcfg,QED", "SAstr", "SAstr,QED.5", "SAstr,QED1", "SAstr^2"]
print("\nSpearman with Boltz-2 on the 164 generated molecules (rows: binding term; columns: modifier)")
print(f"{'':16s}" + "".join(f"{h:>12s}" for h in head))
for b in ["G genscore", "C cnn_aff", "V vina", "P cnn_pose", "min(G,C) [consensus]", "mean(V,C)", "mean(V,P)", "mean(V,C,P)", "min(G,C,V)", "G*V"]:
    print(f"{b:16s}" + "".join(f"{sp(S[b + m].values, gen):+12.2f}" if (b + m) in S else f"{'-':>12s}" for m in mods))
# selection-bias check: choose the best formula of all on a random half, evaluate on the other half
cols = [c for c in S.columns if not c.startswith("raw")]
idx = np.where(gen)[0]; res = []; base = {k: [] for k in ["min(G,C) [consensus] x SA^1.0 cfg 3.5-6 x QED^1.0", "G genscore x SA^1.0 cfg 3.5-6 x QED^1.0", "V vina x SA^1.0 strict 2-4.5", "mean(V,C) x SA^1.0 strict 2-4.5 x QED^1.0"]}
rank_cache = {c: S[c].values for c in cols}
for _ in range(200):
    p = rng.permutation(idx); a, b = p[:len(p) // 2], p[len(p) // 2:]
    tr = {c: spearmanr(rank_cache[c][a], y[a])[0] for c in cols}; best = max(tr, key=tr.get)
    res.append((tr[best], spearmanr(rank_cache[best][b], y[b])[0]))
    for k in base: base[k].append(spearmanr(rank_cache[k][b], y[b])[0])
res = np.array(res); print(f"\nsplit-half (200 splits of the 164): best-of-{len(cols)} on one half {res[:,0].mean():+.2f}, the same formula on the other half {res[:,1].mean():+.2f}")
for k, v in base.items(): print(f"   fixed formula {k:68s} other half {np.mean(v):+.2f}")
# how often the winner is in each family
