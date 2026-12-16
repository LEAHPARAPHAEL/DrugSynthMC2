import json, sys, numpy as np
sys.path.insert(0, "/home/raph/dsmc")
from rdkit import Chem
from rdkit.Chem import QED, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
D = "/tmp/claude-1000/s/330552616342/scratchpad/shape/"
arms = json.load(open(D + "arms2.json"))
rows = {}
for l in open("/home/raph/dsmc/data/buffers/her2/shape_test2/labels.jsonl"):
    r = json.loads(l); rows.setdefault(r["smiles"], {}).update(r["values"])
params = FilterCatalogParams(); params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK); brenk = FilterCatalog(params)
info = {}
for s in rows:
    m = Chem.MolFromSmiles(s)
    info[s] = dict(ha=m.GetNumHeavyAtoms(), arom=rdMolDescriptors.CalcNumAromaticRings(m), qed=QED.qed(m), brenk=brenk.HasMatch(m))
def col(arm, key):
    return np.array([rows[s][key] if key in rows[s] else np.nan for s in arms[arm]["smiles"] if s in rows])
def feat(arm, key):
    return np.array([float(info[s][key]) for s in arms[arm]["smiles"] if s in rows])
def baseline(ha_c, y_c, ha, half=2):
    out = []
    for h in ha:
        sel = np.abs(ha_c - h) <= half
        if sel.sum() < 5: sel = np.abs(ha_c - h) <= half + 3
        out.append(y_c[sel].mean() if sel.sum() else np.nan)
    return np.array(out)
rng = np.random.default_rng(0)
def adj(arm, key, boots=300):
    ha_c, y_c = feat("control2", "ha"), col("control2", key)
    ok = ~np.isnan(y_c); ha_c, y_c = ha_c[ok], y_c[ok]
    ha, y = feat(arm, "ha"), col(arm, key); ok = ~np.isnan(y); ha, y = ha[ok], y[ok]
    est = np.nanmean(y - baseline(ha_c, y_c, ha))
    bs = []
    for _ in range(boots):
        ic = rng.integers(0, len(y_c), len(y_c)); ia = rng.integers(0, len(y), len(y))
        bs.append(np.nanmean(y[ia] - baseline(ha_c[ic], y_c[ic], ha[ia])))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
print(f"{'arm':11s} {'n':>4s} {'KL':>5s} {'HA':>5s} {'arom':>5s} {'QED':>5s} {'Brenk':>5s} | {'GenScore':>8s} {'adj vs control [95% CI]':>28s} | {'UniDock':>7s} {'adj [95% CI]':>24s}")
for a in arms:
    g, u = col(a, "genscore_mean"), col(a, "unidock_affinity")
    ge = adj(a, "genscore_mean"); ue = adj(a, "unidock_affinity")
    print(f"{a:11s} {len(g):4d} {arms[a]['kl_onpolicy']:5.2f} {feat(a,'ha').mean():5.1f} {feat(a,'arom').mean():5.2f} {feat(a,'qed').mean():5.2f} {feat(a,'brenk').mean():5.2f} | {np.nanmean(g):8.2f} {ge[0]:+8.2f} [{ge[1]:+.2f}, {ge[2]:+.2f}]   | {np.nanmean(u):7.2f} {ue[0]:+7.2f} [{ue[1]:+.2f}, {ue[2]:+.2f}]")
print("\nGenScore mean by heavy-atom bin (n):")
bins = [(8, 14), (15, 19), (20, 24), (25, 29), (30, 40)]
print("arm        " + "  ".join(f"{lo}-{hi}".rjust(10) for lo, hi in bins))
for a in arms:
    ha, g = feat(a, "ha"), col(a, "genscore_mean"); ok = ~np.isnan(g); ha, g = ha[:len(g)][ok], g[ok]
    print(f"{a:11s}" + "  ".join((f"{g[(ha>=lo)&(ha<=hi)].mean():6.1f}({((ha>=lo)&(ha<=hi)).sum():3d})" if ((ha>=lo)&(ha<=hi)).sum() else "     -    ") for lo, hi in bins))
