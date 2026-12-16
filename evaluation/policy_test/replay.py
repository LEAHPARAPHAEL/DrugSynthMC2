"""Replay the labelled graph molecules of the two buffers through the generator; keep (codes, beta, chosen) per step."""
import json, pickle, sys, time, multiprocessing as mp
sys.path.insert(0, "/home/raph/dsmc")
OUT = "/tmp/claude-1000/s/330552616342/scratchpad/ptest/replays.pkl"

def load_rows():
    rows = {}
    for d in ("campaign_graph", "campaign_noml"):
        for line in open(f"data/buffers/her2/{d}/labels.jsonl"):
            r = json.loads(line)
            rows.setdefault(r["smiles"], {}).update(r["values"])
    return {s: v["genscore_mean"] for s, v in rows.items() if "genscore_mean" in v}

def init():
    from settings.config import Config, find_config
    from search.base import setup_process
    global CFG
    CFG = Config.from_yaml(find_config("campaign_graph"))
    setup_process(CFG)

def work(smiles):
    from evaluation.reach_graph import build
    from graphgame.state import GraphState
    hw = CFG.heuristic_weight
    def observe(state, move, legal):
        beta = [hw * p for p in state.move_log_priors()]
        return state.policy_codes(legal), beta, legal.index(move)
    try:
        ok, reason, events = build(smiles, GraphState, observe=observe)
    except Exception as e:
        return smiles, None, repr(e)[:80]
    return smiles, (events if ok else None), reason

if __name__ == "__main__":
    rewards = load_rows()
    print(len(rewards), "labelled molecules", flush=True)
    t = time.time()
    out, reasons = {}, {}
    with mp.get_context("spawn").Pool(10, initializer=init) as pool:
        for i, (s, ev, reason) in enumerate(pool.imap_unordered(work, list(rewards), chunksize=8)):
            if ev: out[s] = (rewards[s], ev)
            else: reasons[reason] = reasons.get(reason, 0) + 1
            if i % 500 == 0: print(i, len(out), round(time.time() - t), flush=True)
    print("replayed", len(out), "of", len(rewards), "in", round(time.time() - t), "s")
    for k, v in sorted(reasons.items(), key=lambda x: -x[1])[:6]: print(v, k[:90])
    pickle.dump(out, open(OUT, "wb"))
