"""All Boltz-2 labelled molecules -> result/boltz_formulas/molecules.csv, relabelled in one batch (Uni-Dock + GenScore + CNN, SA, QED)."""
import json, logging, os, sys
import pandas as pd
from rdkit import Chem
from rdkit.Chem import QED
from settings.config import Config, activate
from oracles.registry import make_oracle
from scoring.sa import sa_value
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
config = Config.from_yaml("configs/campaign_sample_net4.yml"); activate(config)
rows = []
def flat(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    Chem.RemoveStereochemistry(m); return Chem.MolToSmiles(m)
r = pd.read_csv("result/boltz_ranked/ranked.csv"); r = r[r.boltz2_prob.notna()]
rows += [dict(smiles=s, prob=p, pic50=c, source=f"top10:{run}") for s, p, c, run in zip(r.smiles, r.boltz2_prob, r.boltz2_pic50, r.run)]
for line in open("data/buffers/her2/campaign_gnrpa_boltz/labels.jsonl"):
    x = json.loads(line)
    if "boltz2_prob" in x["values"]:
        rows.append(dict(smiles=x["smiles"], prob=x["values"]["boltz2_prob"], pic50=x["values"]["boltz2_pic50"], source="audit:campaign_gnrpa_boltz"))
g = pd.read_csv("result/surrogates/her2_3pp0/boltz2_gen/pred_boltz2.csv")
rows += [dict(smiles=s, prob=p, pic50=c, source="generated50") for s, p, c in zip(g.smiles, g.probability, g.pic50)]
b = pd.read_csv("result/docking_audit/her2_enrichment/boltz2_80/pred_boltz2.csv")
m80 = pd.read_csv("result/docking_audit/her2_enrichment/molecules_80.csv")
lab = dict(zip(m80.smiles, m80.source))
rows += [dict(smiles=s, prob=p, pic50=c, source="benchmark:" + lab.get(s, "?")) for s, p, c in zip(b.smiles, b.probability, b.pic50)]
d = pd.DataFrame(rows); d["flat"] = d.smiles.map(flat); d = d[d.flat.notna()]
print(len(d), d.flat.nunique())
d = d.drop_duplicates("flat").reset_index(drop=True)            # first source wins (top10 first)
mols = [Chem.MolFromSmiles(s) for s in d.smiles]
d["heavy_atoms"] = [m.GetNumHeavyAtoms() for m in mols]
d["qed"] = [QED.qed(Chem.MolFromSmiles(s)) for s in d.flat]
d["sa"] = [sa_value(s) for s in d.flat]
out = {}
oracle = make_oracle("unidock_genscore_cnn", config.protein, config)
try:
    for i in range(0, len(d), 64):
        part = list(d.smiles[i:i + 64])
        for s, row in zip(part, oracle.label(part)): out[s] = row
        logging.info("labelled %d/%d", min(i + 64, len(d)), len(d))
finally:
    oracle.close()
cols = sorted({k for r in out.values() for k in r})
for c in cols: d[c] = [out.get(s, {}).get(c) for s in d.smiles]
d.to_csv("result/boltz_formulas/molecules.csv", index=False)
print(d.source.str.split(":").str[0].value_counts().to_dict(), "unlabelled:", d.unidock_affinity.isna().sum())
