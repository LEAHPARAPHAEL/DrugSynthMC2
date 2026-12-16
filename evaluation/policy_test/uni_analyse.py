import json, sys, numpy as np
sys.path.insert(0, "/home/raph/dsmc")
from rdkit import Chem
S = "/tmp/claude-1000/s/330552616342/scratchpad/"
arms = json.load(open(S + "uni/arms_uni.json"))
prior = json.load(open(S + "shape/arms2.json"))
for k in ("control2", "t3_23"): arms["prior:" + k] = prior[k]
rows = {}
for f in ("shape_test2", "uniform_test2"):
    for l in open(f"/home/raph/dsmc/data/buffers/her2/{f}/labels.jsonl"):
        r = json.loads(l); rows.setdefault(r["smiles"], {}).update(r["values"])
ha_of = {}
def ha(s):
    if s not in ha_of: ha_of[s] = Chem.MolFromSmiles(s).GetNumHeavyAtoms()
    return ha_of[s]
def get(arm, key):
    sm = [s for s in arms[arm]["smiles"] if s in rows and key in rows[s]]
    return np.array([ha(s) for s in sm]), np.array([rows[s][key] for s in sm])
def baseline(hc, yc, h, half=2):
    out = []
    for x in h:
        sel = np.abs(hc - x) <= half
        if sel.sum() < 5: sel = np.abs(hc - x) <= half + 3
        out.append(yc[sel].mean() if sel.sum() else np.nan)
    return np.array(out)
rng = np.random.default_rng(0)
def adj(arm, ref, key, boots=300):
    hc, yc = get(ref, key); h, y = get(arm, key)
    est = np.nanmean(y - baseline(hc, yc, h)); bs = []
    for _ in range(boots):
        ic = rng.integers(0, len(yc), len(yc)); ia = rng.integers(0, len(y), len(y))
        bs.append(np.nanmean(y[ia] - baseline(hc[ic], yc[ic], h[ia])))
    return est, *np.percentile(bs, [2.5, 97.5])
refs = [("uniform control", "control_u"), ("prior control", "prior:control2"), ("prior + policy", "prior:t3_23")]
for key, label in (("genscore_mean", "GenScore (higher = better)"), ("unidock_affinity", "Uni-Dock kcal/mol (lower = better)")):
    print(f"\n== {label}: arm minus reference at equal heavy-atom count [95% CI]")
    print(f"{'arm':16s} {'n':>4s} {'KL':>5s} {'HA':>5s} {'mean':>7s} | " + " | ".join(f"vs {n:15s}" for n, _ in refs))
    for a in arms:
        h, y = get(a, key)
        cells = []
        for n, r in refs:
            if r == a: cells.append(" " * 25); continue
            e = adj(a, r, key); cells.append(f"{e[0]:+6.2f} [{e[1]:+.2f},{e[2]:+.2f}]")
        print(f"{a:16s} {len(y):4d} {arms[a].get('kl_onpolicy', 0):5.2f} {h.mean():5.1f} {y.mean():7.2f} | " + " | ".join(cells))
print("\nGenScore mean by heavy-atom bin (n):")
bins = [(8, 14), (15, 19), (20, 24), (25, 29), (30, 45)]
print(f"{'arm':16s}" + "".join(f"{lo}-{hi}".rjust(12) for lo, hi in bins))
for a in arms:
    h, g = get(a, "genscore_mean")
    print(f"{a:16s}" + "".join((f"{g[(h>=lo)&(h<=hi)].mean():7.1f}({((h>=lo)&(h<=hi)).sum():3d})" if ((h>=lo)&(h<=hi)).sum() else "      -     ") for lo, hi in bins))
