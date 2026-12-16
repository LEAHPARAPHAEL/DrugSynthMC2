"""Uniform (heuristic_weight 0) playouts with their move sequences, labelled by the real oracle."""
import dataclasses, json, pickle, random, sys
sys.path.insert(0, "/home/raph/dsmc")
D = "/tmp/claude-1000/s/330552616342/scratchpad/uni/"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
from settings.config import Config, find_config
from search.base import setup_process, new_state
from search.policy import Policy, sample_playout, encode_sequence
from oracles.registry import make_oracles
from learning.buffer import Buffer, canonical
from campaign.label import label_molecules
from utils.smiles_utils import get_valid_smiles

cfg = Config.from_yaml(find_config("campaign_graph"))
setup_process(cfg)
gcfg = dataclasses.replace(cfg.gnrpa, epsilon=0.0)
rng, found, tries = random.Random(2024), {}, 0
while len(found) < N and tries < 4 * N:
    tries += 1
    state = new_state()
    sample_playout(state, Policy(), gcfg, 0.0, rng)
    smi = get_valid_smiles(state) if state.terminal() else None
    c = canonical(smi) if smi else None
    if c and c not in found:
        found[c] = encode_sequence(state.seq)
print(len(found), "distinct uniform molecules from", tries, "playouts", flush=True)
json.dump(found, open(D + "uni_raw.json", "w"))
buf = Buffer("data/buffers/her2/uniform_test")
oracles = make_oracles(cfg.protein, cfg)
print(label_molecules(oracles, buf, list(found), 0, {s: {"slice": "uniform"} for s in found}), flush=True)
for o in oracles: o.close()
rows = {}
for l in open("data/buffers/her2/uniform_test/labels.jsonl"):
    r = json.loads(l); rows.setdefault(r["smiles"], {}).update(r["values"])
out = {s: (rows[s]["genscore_mean"], found[s]) for s in found if s in rows and "genscore_mean" in rows[s]}
pickle.dump(out, open(D + "uni_seqs.pkl", "wb"))
print("labelled with sequences:", len(out), flush=True)
