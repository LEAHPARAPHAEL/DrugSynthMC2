"""Where does the time of a GNRPA search go? (playout / policy adaptation / surrogate featurisation + forward / SA / QED / bookkeeping)
PYTHONPATH=. python -m evaluation.gnrpa_profile --config configs/campaign_sample_gnrpa_vq.yml [--searches 4] [--batch 5] [--device cpu|cuda] [--seed 1]
Runs whole searches in this process (one worker's view) with the campaign's search settings, a serial scorer and wrapped timers. With
--batch the level-1 batch is overridden (the scored batch size per call is then batch); the policy stays exact only for batch 1."""
import argparse, collections, dataclasses, random, time
from settings.config import Config
from campaign.generate import search_config
from scoring.registry import ScorerContext
from search import base, gnrpa as gnrpa_mod
from search.base import make_search, new_state, setup_process

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--searches", type=int, default=4); ap.add_argument("--batch", type=int)
ap.add_argument("--device", default="cpu"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
import os
for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[n] = str(args.threads)
config = Config.from_yaml(args.config)
config.surrogate.predict_device = args.device
config.surrogate.predict_threads = args.threads
if args.batch:
    config.gnrpa.batch = args.batch
config = search_config(config)
setup_process(config)
T, N = collections.defaultdict(float), collections.Counter()
def timed(owner, name, label):
    f = getattr(owner, name)
    def w(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); T[label] += time.perf_counter() - t; N[label] += 1; return r
    setattr(owner, name, w)
timed(gnrpa_mod, "sample_playout", "playout (move generation + policy)")
timed(gnrpa_mod, "adapt", "policy adaptation")
from scoring.cache import ScoreCache
from learning import neural
timed(neural.AttentiveFpModel, "encode", "  surrogate featurisation (SMILES -> graphs)")
timed(neural.NeuralEnsemble, "_forward", "  surrogate collate + forward (per member)")
ctx = ScorerContext(protein=config.protein, search_depth=config.search_depth)
search = make_search(config, ctx, "", ScoreCache())
timed(type(search.scorer), "score_many", "objective: product score_many (all components)")
for scorer in [c[0] for c in search.scorer.components]:
    timed(type(scorer), "score_many", f"  component {scorer.name}")
random.seed(args.seed)
search.run(new_state())                                    # warm-up search (model load, caches): not counted
T.clear(); N.clear(); cache = ScoreCache()
t0 = time.perf_counter(); out = []
for i in range(args.searches):
    s = make_search(config, ctx, "", cache)
    state = s.run(new_state()); out.append(s.stats["playouts"])
    print(f"search {i}: {s.stats['playouts']} playouts, {time.perf_counter() - t0:.1f} s elapsed", flush=True)
total = time.perf_counter() - t0; n = sum(out)
print(f"\n{n} playouts in {total:.1f} s = {1000 * total / n:.1f} ms per playout (device {args.device}, batch {config.gnrpa.batch}, cache hits/misses {cache.stats()})")
for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
    print(f"  {k:55s} {v:8.2f} s  {100 * v / total:5.1f} %  {1000 * v / N[k]:8.2f} ms per call x {N[k]}")
