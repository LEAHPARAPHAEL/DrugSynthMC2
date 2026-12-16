"""Choose the molecules of a campaign run for a long Boltz-2 batch.
python evaluation/boltz_formulas/select_for_boltz.py RUN OUT_DIR [N_BEST=70] [N_STRATA=8x5] [MAX_TANIMOTO=0.7]
Reward = the run's reward evaluated on the TRUE labels: consensus (0..0.8) x SA strict gate (4.5 -> 2.0) x QED^0.5 (0.2 -> 0.4), floor 0.05.
 - `best`: the highest rewards of the whole run, greedily, skipping a molecule too close (ECFP4 Tanimoto > MAX_TANIMOTO) to one already chosen
   (so the list is not one series);
 - `strat`: a random sample of equal size from each quantile bin of the reward over the other molecules of rounds >= 1 (tests the formula
   against Boltz-2 over its whole range, not only at the top).
Molecules that already have a Boltz-2 label (result/boltz_formulas/molecules.csv) are skipped. Output order interleaves the two groups
(so any prefix of the file is balanced, the batch can be cut at any time); writes OUT_DIR/selected.csv."""
import json, os, random, sys
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
run, out = sys.argv[1], sys.argv[2]
n_best = int(sys.argv[3]) if len(sys.argv) > 3 else 70
bins, per_bin = (int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "8x5").split("x"))
max_sim = float(sys.argv[5]) if len(sys.argv) > 5 else 0.7
rows, rnd = {}, {}
for line in open(f"data/buffers/her2/{run}/labels.jsonl"):
    r = json.loads(line); rows.setdefault(r["smiles"], {}).update(r["values"]); rnd.setdefault(r["smiles"], r["round"])
d = pd.DataFrame.from_dict(rows, orient="index"); d.index.name = "smiles"; d = d.reset_index(); d["round"] = d.smiles.map(rnd)
d = d.dropna(subset=["binding_consensus", "sa_score", "qed"]).copy()
def lin(x, a, b, floor=0.05): return np.clip((np.asarray(x, float) - a) / (b - a), 0, 1).clip(floor, 1)
d["reward"] = lin(d.binding_consensus, 0, 0.8) * lin(-d.sa_score, -4.5, -2.0) * lin(d.qed, 0.2, 0.4) ** 0.5
def flat(s):
    m = Chem.MolFromSmiles(s); Chem.RemoveStereochemistry(m); return Chem.MolToSmiles(m)
done = set(pd.read_csv("result/boltz_formulas/molecules.csv").flat)
d["flat"] = d.smiles.map(flat); d = d[~d.flat.isin(done)].drop_duplicates("flat")
fps = {s: AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in d.smiles}
best, best_fps = [], []
for s in d.sort_values("reward", ascending=False).smiles:
    if len(best) >= n_best: break
    if all(DataStructs.TanimotoSimilarity(fps[s], f) <= max_sim for f in best_fps):
        best.append(s); best_fps.append(fps[s])
rest = d[~d.smiles.isin(best) & (d["round"] >= 1)].copy()
rest["bin"] = pd.qcut(rest.reward.rank(method="first"), bins, labels=False)
rng = random.Random(0); strat = []
for b in range(bins):
    pool = list(rest.smiles[rest.bin == b]); rng.shuffle(pool); strat += pool[:per_bin]
info = d.set_index("smiles")
order, bi, si = [], 0, 0
ratio = max(1, round(len(best) / max(len(strat), 1)))
while bi < len(best) or si < len(strat):
    for _ in range(ratio):
        if bi < len(best): order.append((best[bi], "best")); bi += 1
    if si < len(strat): order.append((strat[si], "strat")); si += 1
sel = pd.DataFrame(order, columns=["smiles", "group"]); sel["reward"] = sel.smiles.map(info.reward); sel["round"] = sel.smiles.map(info["round"])
for c in ["binding_consensus", "genscore_mean", "unidock_cnn_affinity", "unidock_affinity", "sa_score", "qed"]: sel[c] = sel.smiles.map(info[c])
sel["heavy_atoms"] = sel.smiles.map(lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms())
os.makedirs(out, exist_ok=True); sel.to_csv(os.path.join(out, "selected.csv"), index=False)
print(len(sel), "molecules:", sel.group.value_counts().to_dict(), "| heavy atoms mean", round(sel.heavy_atoms.mean(), 1), "max", sel.heavy_atoms.max(),
      "| reward best group", round(sel.reward[sel.group == "best"].mean(), 3), "strat group", round(sel.reward[sel.group == "strat"].mean(), 3), "| candidates after skipping the done:", len(d))
