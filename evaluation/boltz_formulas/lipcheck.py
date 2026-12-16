import json, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from rdkit import Chem
from rdkit.Chem import Lipinski, rdMolDescriptors as D
from scoring.lipinski import lipinski_rules_1_to_7
def lip(smi):
    m = Chem.MolFromSmiles(smi); k = Chem.Mol(m); Chem.Kekulize(k, clearAromaticFlags=True)
    rigid = sum(1 for b in k.GetBonds() if b.GetBondTypeAsDouble() in (2.0, 3.0))
    h = Chem.AddHs(m)
    return lipinski_rules_1_to_7(Lipinski.NumHDonors(h), Lipinski.NumHAcceptors(h), D.CalcExactMolWt(h), D.CalcNumAtoms(h), rigid, D.CalcNumRings(m))
def lin(x, a, b, floor=0.05): return np.clip((np.asarray(x, float) - a) / (b - a), 0, 1).clip(floor, 1)
def parts(df):
    G = lin(df.genscore_mean, 10, 80); C = lin(df.unidock_cnn_affinity, 5, 9); V = lin(-df.unidock_affinity, 7.07, 11.53)
    return np.minimum(np.minimum(G, C), V), lin(-df.sa, -4.5, -2.0)
d = pd.read_csv("result/boltz_formulas/molecules.csv"); d["pop"] = d.source.str.split(":").str[0]
d["lip"] = d.smiles.map(lip); gen = (d["pop"] != "benchmark").values; y = d.prob.values; ha = d.heavy_atoms.values
bench = (d["pop"] == "benchmark").values; isb = d.source.str.contains("active").values
M, SA = parts(d); LIP = lin(d.lip, 0, 2); Q5 = lin(d.qed, 0.2, 0.4); Q1 = lin(d.qed, 0.2, 0.6)
def auc(x):
    a = x[bench & isb]; b = x[bench & ~isb]; return (rankdata(np.r_[a, b])[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
def resid(v, z): Z = np.column_stack([np.ones(len(z)), rankdata(z)]); v = rankdata(v); return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
V = {"A: base (min(G,C,V) x SA strict)": M * SA, "B: x QED^0.5 (cap 0.4)": M * SA * Q5 ** .5, "x QED^1 (0.2-0.6)": M * SA * Q1,
     "x LIP^0.5": M * SA * LIP ** .5, "x LIP^1": M * SA * LIP, "x LIP^2": M * SA * LIP ** 2, "x LIP^4": M * SA * LIP ** 4, "x LIP^1 x QED^0.5": M * SA * LIP * Q5 ** .5}
print(f"Lipinskiness on the 244 molecules: mean {d.lip.mean():.2f}, share below 2: {(d.lip<2).mean():.0%}, heavy atoms of those below 2: {d.heavy_atoms[d.lip<2].mean():.0f} (others {d.heavy_atoms[d.lip>=2].mean():.0f}); rho(lip, size) {spearmanr(d.lip, ha)[0]:+.2f}; rho(lip, Boltz) {spearmanr(d.lip[gen], y[gen])[0]:+.2f}")
print(f"{'formula':36s} Boltz gen164  all244  size-removed(gen)  rho(ha)  bench AUROC")
for n, x in V.items():
    x = np.asarray(x); print(f"{n:36s} {spearmanr(x[gen], y[gen])[0]:+.2f}        {spearmanr(x, y)[0]:+.2f}   {spearmanr(resid(x[gen], ha[gen]), resid(y[gen], ha[gen]))[0]:+.2f}               {spearmanr(x, ha)[0]:+.2f}    {auc(x):.2f}")
# the buffers: size profile, including the oversized round-1 molecules of run A
rows = {}; rnd = {}
for run in ["campaign_sample_gnrpa", "campaign_sample_net4", "campaign_sample_tables5", "campaign_sample_gnrpa_v"]:
    for line in open(f"data/buffers/her2/{run}/labels.jsonl"):
        r = json.loads(line); rows.setdefault((run, r["smiles"]), {}).update(r["values"]); rnd[(run, r["smiles"])] = r["round"]
b = pd.DataFrame.from_dict(rows, orient="index"); b.index = pd.MultiIndex.from_tuples(b.index, names=["run", "smiles"]); b = b.reset_index()
b["round"] = [rnd[(r, s)] for r, s in zip(b.run, b.smiles)]
b = b.dropna(subset=["genscore_mean", "unidock_cnn_affinity", "unidock_affinity", "sa_score", "qed"]).copy()
b["sa"] = b.sa_score; b["ha"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in b.smiles]
cache = {}
b["lip"] = [cache.setdefault(s, lip(s)) for s in b.smiles]
M, SA = parts(b); LIP = lin(b.lip, 0, 2); Q5 = lin(b.qed, 0.2, 0.4); Q1 = lin(b.qed, 0.2, 0.6)
F = {"A base": M * SA, "B (QED^0.5 cap .4)": M * SA * Q5 ** .5, "x QED^1": M * SA * Q1, "x LIP^1": M * SA * LIP, "x LIP^2": M * SA * LIP ** 2, "x LIP^4": M * SA * LIP ** 4, "LIP^1 alone": LIP, "QED^1 alone": Q1}
bins = [(0, 18), (18, 22), (22, 26), (26, 30), (30, 36), (36, 42), (42, 99)]
for title, m in [("48k molecules of the earlier sample runs", (b.run != "campaign_sample_gnrpa_v").values), ("run A round 1: 700 oversized molecules the surrogate chose (TRUE labels)", ((b.run == "campaign_sample_gnrpa_v") & (b["round"] == 1)).values)]:
    s = b[m]; print(f"\n{title} (n={len(s)}); heavy-atom bins {bins}\n  share: " + " ".join(f"{((s.ha>=lo)&(s.ha<hi)).mean():5.2f}" for lo, hi in bins))
    for n, f in F.items():
        f = np.asarray(f)[m]; print(f"  {n:20s}" + " ".join(f"{f[((s.ha>=lo)&(s.ha<hi)).values].mean():5.2f}" if ((s.ha>=lo)&(s.ha<hi)).any() else "  -  " for lo, hi in bins) + f"  rho(ha) {spearmanr(f, s.ha)[0]:+.2f}")
