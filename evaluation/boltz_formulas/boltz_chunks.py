"""Boltz-2 on the molecules of a CSV (column `smiles`) in small chunks; every chunk is appended to OUT (resumable, a crash loses one chunk).
PYTHONPATH=. python evaluation/boltz_formulas/boltz_chunks.py SELECTED.csv OUT.csv CHUNK LIMIT WORK_DIR   (the oracle section of configs/campaign_sample_net4.yml)"""
import csv, logging, os, sys
import pandas as pd
from settings.config import Config, activate
from oracles.boltz2 import Boltz2Oracle
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
src, out, chunk, limit, work = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
config = Config.from_yaml("configs/campaign_sample_net4.yml"); activate(config)
config.oracle.keep_files = True
config.oracle.boltz2.timeout = 3600                 # per chunk
config.oracle.work_dir = os.path.abspath(work); os.makedirs(work, exist_ok=True)
d = pd.read_csv(src)
done = set(pd.read_csv(out).smiles) if os.path.exists(out) else set()
todo = [s for s in d.smiles if s not in done][:limit]
oracle = Boltz2Oracle(config.protein, config)
try:
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        try:
            rows = oracle.label(part)
        except Exception as error:                       # a failed chunk is logged and skipped, the batch goes on
            logging.error("chunk %d failed: %s", i // chunk, error); continue
        new = not os.path.exists(out)
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new: w.writerow(["smiles", "boltz2_prob", "boltz2_pic50"])
            for s, r in zip(part, rows): w.writerow([s, r.get("boltz2_prob", ""), r.get("boltz2_pic50", "")])
        logging.info("chunk done: %d/%d", i + len(part), len(todo))
finally:
    oracle.close()
