"""AiZynthFinder (config limits and strict) on the molecules of a Boltz-2 batch whose probability is at least MIN_PROB.
PYTHONPATH=. python evaluation/boltz_formulas/az_after_boltz.py SELECTED.csv BOLTZ.csv OUT.csv [MIN_PROB=0.3]"""
import logging, sys
import pandas as pd
from settings.config import Config, activate
from evaluation.top_check import aizynth
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
sel, boltz, out = sys.argv[1], sys.argv[2], sys.argv[3]
min_prob = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
config = Config.from_yaml("configs/campaign_sample_net4.yml"); activate(config)
d = pd.read_csv(sel).merge(pd.read_csv(boltz), on="smiles")
d = d[d.boltz2_prob >= min_prob].sort_values("boltz2_prob", ascending=False).reset_index(drop=True)
logging.info("%d molecules with probability >= %.2f", len(d), min_prob)
for tag, it, sec in (("standard", config.aizynthfinder.iteration_limit, config.aizynthfinder.time_limit), ("strict", 200, 120)):
    res = aizynth(list(d.smiles), it, sec)
    d[f"az_{tag}_solved"] = [r[0] for r in res]; d[f"az_{tag}_top_score"] = [r[1] for r in res]; d[f"az_{tag}_steps"] = [r[2] for r in res]
    d.to_csv(out, index=False); logging.info("AiZynthFinder %s done: %d solved", tag, int(d[f"az_{tag}_solved"].fillna(False).astype(bool).sum()))
