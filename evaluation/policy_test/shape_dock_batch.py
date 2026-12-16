"""Seconds per molecule of the Uni-Dock oracle at several batch sizes (generated molecules of the graph buffers)."""
import json, sys, time, dataclasses, random
sys.path.insert(0, "/home/raph/dsmc")
from settings.config import Config, find_config
from oracles.registry import make_oracle
cfg = Config.from_yaml(find_config("campaign_graph"))
cfg.oracle.use = ["unidock"]
smiles = sorted({json.loads(l)["smiles"] for l in open("data/buffers/her2/campaign_noml/labels.jsonl")})
random.Random(1).shuffle(smiles)
oracle = make_oracle("unidock", cfg.protein, cfg)
oracle.label(smiles[:8])                                    # warm-up (CUDA, file caches)
pos = 8
for size in (4, 8, 16, 32, 64, 128):
    reps = max(1, 128 // size)
    t, n, ok = time.time(), 0, 0
    for _ in range(reps):
        batch = smiles[pos:pos + size]; pos += size
        rows = oracle.label(batch)
        n += len(batch); ok += sum(1 for r in rows if r)
    dt = time.time() - t
    print(f"batch {size:4d}: {dt / n:.3f} s per molecule ({n} molecules, {ok} labelled, {reps} calls, {dt / reps:.1f} s per call)", flush=True)
