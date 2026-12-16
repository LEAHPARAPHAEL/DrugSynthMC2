"""Move sequences of the labelled graph molecules (BFS rebuild), encoded for learning.policy_fit.Replays."""
import json, pickle, sys, time, multiprocessing as mp
sys.path.insert(0, "/home/raph/dsmc")
OUT = "/tmp/claude-1000/s/330552616342/scratchpad/shape/seqs.pkl"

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
    setup_process(Config.from_yaml(find_config("campaign_graph")))

def work(smiles):
    from evaluation.reach_graph import build
    from graphgame.state import GraphState
    from search.policy import encode_sequence
    moves = []
    def observe(state, move, legal):
        moves.append(move)
        return None
    try:
        ok, reason, _ = build(smiles, GraphState, observe=observe)
    except Exception as e:
        return smiles, None
    return smiles, (encode_sequence(moves) if ok else None)

if __name__ == "__main__":
    rewards = load_rows()
    print(len(rewards), "labelled", flush=True)
    out, t = {}, time.time()
    with mp.get_context("spawn").Pool(10, initializer=init) as pool:
        for s, enc in pool.imap_unordered(work, list(rewards), chunksize=8):
            if enc: out[s] = (rewards[s], enc)
    print("sequences", len(out), round(time.time() - t), "s")
    pickle.dump(out, open(OUT, "wb"))
