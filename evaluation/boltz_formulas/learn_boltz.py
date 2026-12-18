"""Can a small model trained on a few hundred Boltz-2 labels predict the Boltz-2 binder probability of generated molecules better than the
oracle's own columns? Out-of-fold Spearman on the GENERATED molecules (the benchmark's binders / decoys only help training), grouped cross-validation:
 - scaffold: whole Murcko scaffolds (and their ECFP4-clustered neighbours at 0.6) are held out together, 5 folds x 4 repeats;
 - source: leave one run / selection group out (a model trained on other runs predicts a new one).
PYTHONPATH=. python evaluation/boltz_formulas/learn_boltz.py [OUT.csv]
Feature sets: oracle (GenScore, CNN affinity, CNN pose probability, Vina-type energy, SA, QED, heavy atoms), desc (RDKit descriptors),
fp (ECFP4 counts, 1024), and combinations. Models: ridge, random forest, gradient boosting."""
import json, sys, warnings
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr, rankdata
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
RDLogger.DisableLog("rdApp.*"); warnings.filterwarnings("ignore")

def flat(s):
    m = Chem.MolFromSmiles(s); Chem.RemoveStereochemistry(m); return Chem.MolToSmiles(m)
cols = ["genscore_mean", "unidock_cnn_affinity", "unidock_cnn_score", "unidock_affinity", "sa", "qed", "heavy_atoms"]
a = pd.read_csv("result/boltz_formulas/molecules.csv")
a["group"] = np.where(a.source.str.startswith("benchmark"), "benchmark", "gen:" + a.source.str.replace("top10:campaign_", "top10:", regex=False))
a = a.rename(columns={"prob": "y"})[["smiles", "y", "group"] + cols]
buf = {}
for line in open("data/buffers/her2/campaign_sample_gnrpa_vq/labels.jsonl"):
    r = json.loads(line); buf.setdefault(r["smiles"], {}).update(r["values"])
def from_buffer(path, group_of):
    b = pd.read_csv(path); out = []
    for _, r in b.iterrows():
        v = buf.get(r.smiles)
        if v is None or pd.isna(r.boltz2_prob) or "unidock_cnn_score" not in v: continue
        out.append({"smiles": r.smiles, "y": r.boltz2_prob, "group": group_of(r.smiles), "genscore_mean": v["genscore_mean"], "unidock_cnn_affinity": v["unidock_cnn_affinity"],
                    "unidock_cnn_score": v["unidock_cnn_score"], "unidock_affinity": v["unidock_affinity"], "sa": v["sa_score"], "qed": v["qed"],
                    "heavy_atoms": Chem.MolFromSmiles(r.smiles).GetNumHeavyAtoms()})
    return pd.DataFrame(out)
sel = pd.read_csv("result/boltz_run_B/selected.csv").set_index("smiles").group
b = from_buffer("result/boltz_run_B/boltz2.csv", lambda s: "gen:runB_" + sel.get(s, "top10"))
b2 = from_buffer("result/boltz_run_B/boltz2_top10.csv", lambda s: "gen:runB_top10")
cov = pd.read_csv("result/boltz_coverage/selected.csv").rename(columns={"sa_score": "sa"}).set_index("smiles")
c = pd.read_csv("result/boltz_coverage/boltz2.csv").dropna(subset=["boltz2_prob"])
c = pd.DataFrame({"smiles": c.smiles, "y": c.boltz2_prob, "group": "gen:coverage", **{k: c.smiles.map(cov[k]) for k in cols}}).dropna()
d = pd.concat([a, b, b2, c], ignore_index=True)
d["flat"] = d.smiles.map(flat); d = d.drop_duplicates("flat").reset_index(drop=True)
mols = [Chem.MolFromSmiles(s) for s in d.smiles]
def desc(m):
    return [Descriptors.MolWt(m), Descriptors.MolLogP(m), rdMolDescriptors.CalcTPSA(m), rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m),
            rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcNumRings(m),
            rdMolDescriptors.CalcFractionCSP3(m), sum(x.GetSymbol() == "N" for x in m.GetAtoms()), sum(x.GetSymbol() == "O" for x in m.GetAtoms()),
            sum(x.GetSymbol() in ("F", "Cl", "Br") for x in m.GetAtoms()), sum(x.GetSymbol() == "S" for x in m.GetAtoms()),
            sum(1 for x in m.GetAtoms() if x.GetSymbol() == "N" and x.GetIsAromatic() and x.GetTotalNumHs() == 0),
            sum(1 for x in m.GetAtoms() if x.GetSymbol() == "N" and x.GetTotalNumHs() > 0)]
X_desc = np.array([desc(m) for m in mols])
def ecfp(m):
    v = np.zeros(1024); fp = AllChem.GetHashedMorganFingerprint(m, 2, nBits=1024)
    for k, n in fp.GetNonzeroElements().items(): v[k] = n
    return v
X_fp = np.array([ecfp(m) for m in mols])
X_or = d[cols].to_numpy(float)
# the single hand formula that tracked Boltz-2 best in the formula study (strict SA gate x Vina-type energy)
lin = lambda x, lo, hi: np.clip((x - lo) / (hi - lo), 0, 1)
hand = lin(-d.sa, -4.5, -2.0).to_numpy() * lin(-d.unidock_affinity, 7.07, 11.53).to_numpy()
y = d.y.to_numpy(); gen = d.group.str.startswith("gen:").to_numpy(); size = d.heavy_atoms.to_numpy(float)
print(f"{len(d)} molecules ({gen.sum()} generated, {(~gen).sum()} benchmark); groups: {d[gen].group.value_counts().to_dict()}")
# folds
scaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols]
def clusters(thr=0.6):
    lab = -np.ones(len(d), int); n = 0
    for i in range(len(d)):
        if lab[i] >= 0: continue
        lab[i] = n
        for j, s in enumerate(DataStructs.BulkTanimotoSimilarity(fps[i], fps)):
            if s >= thr and lab[j] < 0: lab[j] = n
        n += 1
    return lab
cl = clusters()
def scaffold_folds(rep, k=5):
    rng = np.random.RandomState(rep); ids = rng.permutation(cl.max() + 1); fold_of = {c: i % k for i, c in enumerate(ids)}
    f = np.array([fold_of[c] for c in cl]); return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]
def source_folds():
    return [(np.where(d.group != g)[0], np.where(d.group == g)[0]) for g in sorted(d[gen].group.unique()) if (d.group == g).sum() >= 8]
def models():
    return {"ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))),
            "forest": lambda: RandomForestRegressor(300, min_samples_leaf=3, max_features=0.4, n_jobs=3, random_state=0),
            "boost": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=8, random_state=0)}
X_sq = d[["sa", "qed"]].to_numpy(float)          # SA and QED are computable from the molecule alone (the search has them exactly)
sets = {"oracle": [X_or], "desc": [X_desc], "oracle+desc": [X_or, X_desc], "fp": [X_fp], "oracle+desc+fp": [X_or, X_desc, X_fp],
        "struct": [X_desc, X_sq], "struct+fp": [X_desc, X_sq, X_fp]}      # struct = no docking column: usable as a search objective directly
def partial(p, t, mask):
    """Spearman of p and t with the heavy-atom count regressed out of both ranks."""
    rp, rt, rs = (rankdata(v[mask]) for v in (p, t, size))
    res = lambda r: r - np.polyval(np.polyfit(rs, r, 1), rs)
    return spearmanr(res(rp), res(rt))[0]
def evaluate(folds_list, name):
    rows = []
    for fs, ms in sets.items():
        X = np.hstack(ms)
        for mn, make in models().items():
            if mn == "ridge" and fs.endswith("fp"): continue
            oof = []
            for folds in folds_list:
                p = np.full(len(d), np.nan)
                for tr, te in folds:
                    mdl = make().fit(X[tr], y[tr]); p[te] = mdl.predict(X[te])
                oof.append(p)
            ok = gen & ~np.isnan(oof[0])
            rhos = [spearmanr(p[ok], y[ok])[0] for p in oof]; prs = [partial(p, y, ok) for p in oof]
            rows.append((name, fs, mn, np.mean(rhos), np.std(rhos), np.mean(prs)))
    return rows
rows = evaluate([scaffold_folds(r) for r in range(4)], "scaffold") + evaluate([source_folds()], "source")
ok = gen
print("\nsingle features / hand formula on the generated molecules (no training): Spearman with Boltz-2, size removed")
for n, v in [("GenScore", d.genscore_mean), ("CNN affinity", d.unidock_cnn_affinity), ("CNN pose prob", d.unidock_cnn_score), ("-Vina-type", -d.unidock_affinity),
             ("-SA", -d.sa), ("QED", d.qed), ("heavy atoms", d.heavy_atoms), ("strict SA gate x Vina", hand)]:
    v = np.asarray(v, float); print(f"  {n:24s} {spearmanr(v[ok], y[ok])[0]:+.2f}  size-removed {partial(v, y, ok):+.2f}")
res = pd.DataFrame(rows, columns=["cv", "features", "model", "spearman", "sd_over_repeats", "size_removed"])
print("\n" + res.round(2).to_string(index=False))
res.to_csv(sys.argv[1] if len(sys.argv) > 1 else "result/boltz_run_B/learn_boltz.csv", index=False)

# ---------------------------------------------------------------- further checks (2026-12-16)
from sklearn.metrics import roc_auc_score
print("\n--- top of the ranking (generated molecules; mean Boltz-2 probability of the top 20 % by each predictor, share above 0.4) ---")
def oof_pred(fs, mn, folds_list):
    X = np.hstack(sets[fs]); out = []
    for folds in folds_list:
        p = np.full(len(d), np.nan)
        for tr, te in folds: p[te] = models()[mn]().fit(X[tr], y[tr]).predict(X[te])
        out.append(p)
    return out
def top_stats(p, k=0.2):
    idx = np.where(gen & ~np.isnan(p))[0]; top = idx[np.argsort(-p[idx])[: int(k * len(idx))]]
    return y[top].mean(), (y[top] > 0.4).mean()
print(f"  all generated: mean {y[gen].mean():.3f}, share above 0.4 {(y[gen] > 0.4).mean():.2f}")
for n, p in [("strict SA gate x Vina (hand)", hand), ("-Vina-type", -d.unidock_affinity.to_numpy()), ("GenScore", d.genscore_mean.to_numpy())]:
    m, s = top_stats(np.asarray(p, float)); print(f"  {n:34s} top 20 %: mean {m:.3f}, above 0.4 {s:.2f}")
for fs, mn in [("oracle", "forest"), ("fp", "forest"), ("struct+fp", "forest"), ("oracle+desc+fp", "forest")]:
    for cvname, fl in (("scaffold", [scaffold_folds(0)]), ("source", [source_folds()])):
        m, s = top_stats(oof_pred(fs, mn, fl)[0]); print(f"  {fs + ' ' + mn + ' (' + cvname + ' CV)':34s} top 20 %: mean {m:.3f}, above 0.4 {s:.2f}")
print("\n--- trained on the GENERATED molecules only, tested on the 80 benchmark molecules (40 known HER2 binders vs 40 decoys): AUROC ---")
bench = ~gen; truth = d.group.eq("benchmark").to_numpy() & d.smiles.isin(a[a.group == "benchmark"].smiles).to_numpy()
is_active = a.set_index("smiles").loc[d.smiles[bench]].index  # placeholder to keep order explicit
src = pd.read_csv("result/boltz_formulas/molecules.csv").set_index("smiles").source
label = d.smiles.map(src).fillna("").str.endswith("active").to_numpy()
print(f"  Boltz-2 itself {roc_auc_score(label[bench], y[bench]):.2f}; GenScore {roc_auc_score(label[bench], d.genscore_mean[bench]):.2f}; -Vina-type {roc_auc_score(label[bench], -d.unidock_affinity[bench]):.2f}; hand formula {roc_auc_score(label[bench], hand[bench]):.2f}")
tr = np.where(gen)[0]; te = np.where(bench)[0]
for fs, mn in [("oracle", "forest"), ("oracle+desc", "forest"), ("fp", "forest"), ("struct+fp", "forest"), ("oracle+desc+fp", "forest"), ("oracle+desc+fp", "boost")]:
    p = models()[mn]().fit(np.hstack(sets[fs])[tr], y[tr]).predict(np.hstack(sets[fs])[te])
    print(f"  {fs + ' ' + mn:28s} AUROC {roc_auc_score(label[te], p):.2f}")
print("\n--- learning curve (scaffold CV, 4 repeats, Spearman on generated; training molecules drawn at random from the training folds) ---")
for fs, mn in [("oracle", "forest"), ("fp", "forest"), ("struct+fp", "forest"), ("oracle+desc+fp", "forest")]:
    X = np.hstack(sets[fs]); line = []
    for n in (60, 120, 200, 300, 10**9):
        rhos = []
        for rep in range(4):
            rng = np.random.RandomState(rep); p = np.full(len(d), np.nan)
            for tr, te in scaffold_folds(rep):
                sub = rng.permutation(tr)[: min(n, len(tr))]; p[te] = models()[mn]().fit(X[sub], y[sub]).predict(X[te])
            ok2 = gen & ~np.isnan(p); rhos.append(spearmanr(p[ok2], y[ok2])[0])
        line.append(f"n<={min(n, 302)}: {np.mean(rhos):.2f}")
    print(f"  {fs + ' ' + mn:28s} " + "  ".join(line))
