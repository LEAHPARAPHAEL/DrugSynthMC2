import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
rng = np.random.default_rng(2)
S = pd.read_pickle("result/boltz_formulas/scores.pkl")
d = pd.read_csv("result/boltz_formulas/molecules.csv"); d["pop"] = d.source.str.split(":").str[0]
y = d.prob.values; gen = (d["pop"] != "benchmark").values; ha = d.heavy_atoms.values
def resid(v, z): z = np.column_stack([np.ones(len(z)), rankdata(z)]); v = rankdata(v); return v - z @ np.linalg.lstsq(z, v, rcond=None)[0]
def part(x, m): return spearmanr(resid(x[m], ha[m]), resid(y[m], ha[m]))[0]
base = "min(G,C) [consensus] x SA^1.0 cfg 3.5-6 x QED^1.0"
F = {"current consensus config": base, "current night-3 style": "G genscore x SA^1.0 cfg 3.5-6 x QED^1.0", "G alone": "G genscore", "V alone": "V vina",
     "V x SA strict": "V vina x SA^1.0 strict 2-4.5", "mean(V,C) x SA strict": "mean(V,C) x SA^1.0 strict 2-4.5", "mean(V,P) x SA strict": "mean(V,P) x SA^1.0 strict 2-4.5",
     "min(G,V) x SA strict": "min(G,V) x SA^1.0 strict 2-4.5", "G*V x SA strict": "G*V x SA^1.0 strict 2-4.5", "min(G,C,V) x SA strict": "min(G,C,V) x SA^1.0 strict 2-4.5", "G x SA strict": "G genscore x SA^1.0 strict 2-4.5"}
idx = np.where(gen)[0]; k = 20
print(f"{'formula':28s} {'size-removed':>12s} {'top20 mean Boltz':>17s} {'top20 >0.5':>10s} {'d vs current [95% paired boot]':>34s}")
cur = S[base].values
for lab, n in F.items():
    x = S[n].values; top = idx[np.argsort(-x[idx])[:k]]
    diffs = []
    for _ in range(1500):
        b = rng.choice(idx, len(idx)); diffs.append(spearmanr(x[b], y[b])[0] - spearmanr(cur[b], y[b])[0])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"{lab:28s} {part(x, gen):+12.2f} {y[top].mean():17.2f} {int((y[top] > 0.5).sum()):10d} {spearmanr(x[gen], y[gen])[0] - spearmanr(cur[gen], y[gen])[0]:+.2f} [{lo:+.2f},{hi:+.2f}]")
print("random 20 of generated: mean Boltz", round(y[gen].mean(), 2), "; share >0.5:", round((y[gen] > 0.5).mean(), 3), "; best possible top20:", round(np.sort(y[gen])[-k:].mean(), 2))
# within top-10-pick runs only and the 'generated50' (GenScore-extreme) populations
for pop in ["top10", "audit", "generated50"]:
    m = (d["pop"] == pop).values
    print(f"{pop:12s} n={m.sum():3d} " + "  ".join(f"{lab.split(' ')[0]+(' x SAstr' if 'strict' in n else '')}:{spearmanr(S[n].values[m], y[m])[0]:+.2f}" for lab, n in list(F.items())[:5]))
