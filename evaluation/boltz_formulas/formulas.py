import json, itertools, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
rng = np.random.default_rng(0)
d = pd.read_csv("result/boltz_formulas/molecules.csv")
d["pop"] = d.source.str.split(":").str[0]
# bounds for the Vina-type energy from an independent buffer (campaign_sample_gnrpa, all rounds)
v = [json.loads(l)["values"].get("unidock_affinity") for l in open("data/buffers/her2/campaign_sample_gnrpa/labels.jsonl")]
v = np.array([x for x in v if x is not None]); lo_v, hi_v = np.percentile(-v, [5, 95]); print("vina bounds (5/95 pct of the sample_gnrpa buffer):", round(lo_v, 2), round(hi_v, 2))
def lin(x, a, b, floor=0.05): return np.clip((x - a) / (b - a), 0, 1).clip(floor, 1)
G = lin(d.genscore_mean, 10, 80); C = lin(d.unidock_cnn_affinity, 5, 9); V = lin(-d.unidock_affinity, lo_v, hi_v); P = d.unidock_cnn_score.clip(0.05, 1)
B = {"G genscore": G, "C cnn_aff": C, "V vina": V, "P cnn_pose": P,
     "min(G,C) [consensus]": np.minimum(G, C), "min(V,C)": np.minimum(V, C), "min(G,V)": np.minimum(G, V), "min(G,C,V)": np.minimum(np.minimum(G, C), V),
     "mean(V,C)": (V + C) / 2, "V*C": V * C, "mean(V,P)": (V + P) / 2, "V*P": V * P, "mean(V,C,P)": (V + C + P) / 3, "mean(G,V)": (G + V) / 2, "G*V": G * V, "mean(G,C,V)": (G + C + V) / 3,
     "min(V,P)": np.minimum(V, P), "min(C,P)": np.minimum(C, P)}
SAf = {"SA cfg 3.5-6": lin(-d.sa, -6, -3.5), "SA strict 2-4.5": lin(-d.sa, -4.5, -2)}
QEDf = {"QED cfg 0.2-0.6": lin(d.qed, 0.2, 0.6)}
pops = {"all 244": np.ones(len(d), bool), "generated 164": (d["pop"] != "benchmark").values, "top picks 114": d["pop"].isin(["top10", "audit"]).values,
        "generated50": (d["pop"] == "generated50").values, "benchmark 80": (d["pop"] == "benchmark").values}
y = d.prob.values; bench = (d["pop"] == "benchmark").values
isbind = d.source.str.contains("active").values
def sp(x, m): return spearmanr(x[m], y[m])[0]
def auc(x, m):
    m = m & bench; a = x[m & isbind]; b = x[m & ~isbind]; return (rankdata(np.r_[a, b])[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
rows = []; scores = {}
def add(name, x, extra=None):
    scores[name] = np.asarray(x, float)
    r = {"formula": name}; r.update({k: sp(scores[name], m) for k, m in pops.items()}); r["binder-vs-decoy AUROC"] = auc(scores[name], bench); rows.append(r)
for bn, b in B.items():
    for sn, sw in [("-", None), ("SA^0.5", 0.5), ("SA^1", 1.0), ("SA^2", 2.0)]:
        for sv in ([None] if sw is None else list(SAf)):
            for qw in (0, 0.5, 1.0):
                x = b.copy()
                name = bn
                if sw is not None: x = x * SAf[sv] ** sw; name += f" x {sv.replace('SA ', 'SA^' + str(sw) + ' ')}"
                if qw: x = x * QEDf["QED cfg 0.2-0.6"] ** qw; name += f" x QED^{qw}"
                add(name, x)
# single raw columns for reference
for nm, x in {"raw -SA": -d.sa, "raw QED": d.qed, "raw -heavy atoms": -d.heavy_atoms, "raw GenScore": d.genscore_mean, "raw CNN aff": d.unidock_cnn_affinity, "raw -Vina": -d.unidock_affinity, "raw CNN pose": d.unidock_cnn_score,
              "SA strict x QED": SAf["SA strict 2-4.5"] * QEDf["QED cfg 0.2-0.6"], "SA strict alone": SAf["SA strict 2-4.5"]}.items(): add(nm, x)
R = pd.DataFrame(rows).drop_duplicates("formula")
R.to_csv("result/boltz_formulas/formulas.csv", index=False)
print(len(R), "formulas")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print("\n== reference columns"); print(R[R.formula.str.startswith("raw") | R.formula.str.startswith("SA strict")].round(2).to_string(index=False))
key = "generated 164"
print("\n== baselines"); 
for nm in ["G genscore x SA^1.0 cfg 3.5-6 x QED^1.0", "min(G,C) [consensus] x SA^1.0 cfg 3.5-6 x QED^1.0", "min(G,C) [consensus]", "G genscore"]:
    pass
print(R[R.formula.str.contains("^G genscore$|^min\\(G,C\\) \\[consensus\\]$|SA\\^1.0 SA\\^|3.5-6 x QED")].shape)
print("\n== top 25 by Spearman on generated 164"); print(R.sort_values(key, ascending=False).head(25).round(2).to_string(index=False))
print("\n== bottom 5"); print(R.sort_values(key).head(5).round(2).to_string(index=False))
scores_df = pd.DataFrame(scores); scores_df.to_pickle("result/boltz_formulas/scores.pkl")
