import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
from rdkit import Chem
d = pd.read_csv("result/boltz_formulas/molecules.csv"); d["pop"] = d.source.str.split(":").str[0]; gen = (d["pop"] != "benchmark").values; y = d.prob.values
def lin(x, a, b, floor=0.05): return np.clip((x - a) / (b - a), 0, 1).clip(floor, 1)
def terms(df, ha):
    G = lin(df.genscore_mean, 10, 80); C = lin(df.unidock_cnn_affinity, 5, 9); V = lin(-df.unidock_affinity, 7.07, 11.53)
    SA = lin(-df.sa if "sa" in df else -df.sa_score, -4.5, -2.0)
    return G, C, V, SA, np.minimum(np.minimum(G, C), V)
G, C, V, SA, M = terms(d, d.heavy_atoms.values); ha = d.heavy_atoms.values
variants = {}
for k in (0, 0.5, 1.0, 1.5):
    variants[f"min(G,C,V) x SA / (ha/25)^{k}"] = M * SA / (ha / 25) ** k
variants["V per atom x SA (ligand efficiency, raw)"] = (-d.unidock_affinity / ha) * SA
variants["min(G,C,V)/ha^1 only"] = M / (ha / 25)
print("Boltz-2 Spearman on generated 164 / all 244 / size-removed rho with ha:")
for n, x in variants.items():
    x = np.asarray(x); print(f"  {n:46s} {spearmanr(x[gen], y[gen])[0]:+.2f}  {spearmanr(x, y)[0]:+.2f}   rho(ha) {spearmanr(x, ha)[0]:+.2f}")
# size profile on the sample-run buffers (48k molecules)
rows = {}
for run in ["campaign_sample_gnrpa", "campaign_sample_net4", "campaign_sample_tables5"]:
    for line in open(f"data/buffers/her2/{run}/labels.jsonl"):
        r = json.loads(line); rows.setdefault(r["smiles"], {}).update(r["values"])
b = pd.DataFrame.from_dict(rows, orient="index").dropna(subset=["genscore_mean", "unidock_cnn_affinity", "unidock_affinity", "sa_score"])
b["ha"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in b.index]
G, C, V, SA, M = terms(b, b.ha.values)
bins = [(0, 18), (18, 22), (22, 26), (26, 30), (30, 36), (36, 99)]
print("\nmean value by heavy-atom bin", bins)
for k in (0, 0.5, 1.0, 1.5):
    v = (M * SA / (b.ha.values / 25) ** k).values if hasattr(M * SA, "values") else M * SA / (b.ha.values / 25) ** k
    v = np.asarray(v); print(f"  k={k}: " + " ".join(f"{v[(b.ha.values >= lo) & (b.ha.values < hi)].mean():.3f}" for lo, hi in bins) + f"   rho(ha) {spearmanr(v, b.ha)[0]:+.2f}")
print("  share of molecules per bin:", " ".join(f"{((b.ha >= lo) & (b.ha < hi)).mean():.2f}" for lo, hi in bins))
