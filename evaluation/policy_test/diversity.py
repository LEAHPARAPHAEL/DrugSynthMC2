import json, pickle, sys, numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
D = "/tmp/claude-1000/s/330552616342/scratchpad/ptest/"
arms = json.load(open(D + "arms.json"))
train = set(pickle.load(open(D + "replays.pkl", "rb")))
rng = np.random.default_rng(0)
for a, v in arms.items():
    mols = [Chem.MolFromSmiles(s) for s in v["smiles"]]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols]
    sims = [DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in rng.integers(0, len(fps), (4000, 2)) if i != j]
    scaf = {MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols}
    print(f"{a:11s} internal diversity {1 - np.mean(sims):.3f}  scaffolds/molecule {len(scaf) / len(mols):.2f}  in training set {np.mean([s in train for s in v['smiles']]):.3f}")
