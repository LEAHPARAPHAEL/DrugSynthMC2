"""Coverage / disagreement molecules for a Boltz-2 batch (formula discovery needs a wide score range, the earlier labels are all picked by formulas).
PYTHONPATH=. python evaluation/boltz_formulas/select_coverage.py OUT_DIR [N_PRIOR=40 N_DISAGREE=40 N_LOW=20] [MAX_TANIMOTO=0.7]
Pool: the buffers of RUNS (labels of one oracle pipeline), molecules of 12-40 heavy atoms, SA <= 6, no Boltz-2 label yet.
 - `prior`: random round-0 playouts (the prior's own molecules, never chosen by any score);
 - `disagree`: rounds >= 1, the largest rank gaps (within heavy-atom bins of 4, so not only size) between two of GenScore, CNN affinity,
   -Vina-type energy, CNN pose probability: 4 pairs, both directions, equal numbers;
 - `low`: random molecules of the lowest quarter of min-normalised consensus (widens the bottom of the range).
Output order interleaves the three groups (a prefix is balanced); writes OUT_DIR/selected.csv."""
import json, os, random, sys
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
RUNS = ["campaign_sample_gnrpa_vq", "campaign_sample_gnrpa", "campaign_sample_net4", "campaign_sample_tables5", "campaign_sample_nmcs"]
out = sys.argv[1]
n_prior, n_dis, n_low = (int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "40x40x20").split("x"))
max_sim = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
frames = []
for run in RUNS:
    rows, rnd = {}, {}
    for line in open(f"data/buffers/her2/{run}/labels.jsonl"):
        r = json.loads(line); rows.setdefault(r["smiles"], {}).update(r["values"]); rnd.setdefault(r["smiles"], r["round"])
    f = pd.DataFrame.from_dict(rows, orient="index"); f["round"] = pd.Series(rnd); f["run"] = run; frames.append(f)
d = pd.concat(frames); d.index.name = "smiles"; d = d.reset_index()
need = ["genscore_mean", "unidock_cnn_affinity", "unidock_affinity", "unidock_cnn_score", "sa_score", "qed"]
d = d.dropna(subset=need).copy()
def flat(s):
    m = Chem.MolFromSmiles(s); Chem.RemoveStereochemistry(m); return Chem.MolToSmiles(m)
d["flat"] = d.smiles.map(flat); d = d.drop_duplicates("flat")
d["heavy_atoms"] = d.smiles.map(lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms())
d = d[d.heavy_atoms.between(12, 40) & (d.sa_score <= 6)]
d = d[~d.flat.isin(set(pd.read_csv("result/boltz_formulas/molecules.csv").flat))]
done = "result/boltz_run_B/boltz2.csv"
d = d[~d.smiles.isin(set(pd.read_csv(done).smiles))]
fps = {s: AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in d.smiles}
rng = random.Random(0); chosen, chosen_fps = {}, []
def take(candidates, n, group):
    got = 0
    for s in candidates:
        if got >= n: break
        if s in chosen or any(DataStructs.TanimotoSimilarity(fps[s], f) > max_sim for f in chosen_fps): continue
        chosen[s] = group; chosen_fps.append(fps[s]); got += 1
    return got
pool = list(d.smiles[d["round"] == 0]); rng.shuffle(pool); take(pool, n_prior, "prior")
r = d[d["round"] >= 1].copy(); r["bin"] = r.heavy_atoms // 4
cols = {"G": r.genscore_mean, "C": r.unidock_cnn_affinity, "V": -r.unidock_affinity, "P": r.unidock_cnn_score}
for k, v in cols.items(): r["r" + k] = v.groupby(r["bin"]).rank(pct=True)
pairs = [("G", "V"), ("G", "C"), ("V", "P"), ("C", "P")]
per = max(1, n_dis // (2 * len(pairs)))
for a, b in pairs:
    gap = r["r" + a] - r["r" + b]
    take(list(gap.sort_values(ascending=False).index.map(r.smiles.get)), per, f"dis_{a}>{b}")
    take(list(gap.sort_values().index.map(r.smiles.get)), per, f"dis_{b}>{a}")
norm = np.minimum.reduce([np.clip((r.genscore_mean - 10) / 70, 0, 1), np.clip((r.unidock_cnn_affinity - 5) / 4, 0, 1), np.clip((-r.unidock_affinity - 7.07) / 4.46, 0, 1)])
low = list(r.smiles[norm <= np.quantile(norm, 0.25)]); rng.shuffle(low); take(low, n_low, "low")
sel = pd.DataFrame({"smiles": list(chosen), "group": list(chosen.values())}).merge(d.drop_duplicates("smiles"), on="smiles")
cols_keep = ["smiles", "group", "run", "round", "genscore_mean", "unidock_cnn_affinity", "unidock_affinity", "unidock_cnn_score", "sa_score", "qed", "heavy_atoms"]
sel = sel[cols_keep]
sel["kind"] = sel.group.str.split("_").str[0]
queues = {k: list(g.index) for k, g in sel.groupby("kind")}; order = []
while any(queues.values()):
    for k in list(queues):
        if queues[k]: order.append(queues[k].pop(0))
sel = sel.loc[order].drop(columns="kind")
os.makedirs(out, exist_ok=True); sel.to_csv(os.path.join(out, "selected.csv"), index=False)
print(len(sel), sel.group.value_counts().to_dict(), "| heavy atoms mean", round(sel.heavy_atoms.mean(), 1), "| pool", len(d))
