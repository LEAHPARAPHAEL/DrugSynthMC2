"""Label all sampled molecules (shuffled together, one oracle call stream) into data/buffers/her2/policy_test."""
import json, random, sys
sys.path.insert(0, "/home/raph/dsmc")
D = "/tmp/claude-1000/s/330552616342/scratchpad/ptest/"
from settings.config import Config, find_config
from search.base import setup_process
from oracles.registry import make_oracles
from learning.buffer import Buffer
from campaign.label import label_molecules
cfg = Config.from_yaml(find_config("campaign_graph"))
setup_process(cfg)
arms = json.load(open(D + "arms.json"))
allsmi = sorted({s for a in arms.values() for s in a["smiles"]})
random.Random(7).shuffle(allsmi)
buf = Buffer("data/buffers/her2/policy_test")
oracles = make_oracles(cfg.protein, cfg)
print(len(allsmi), "molecules to label", flush=True)
print(label_molecules(oracles, buf, allsmi, 0, {s: {"slice": "policy_test"} for s in allsmi}))
for o in oracles: o.close()
