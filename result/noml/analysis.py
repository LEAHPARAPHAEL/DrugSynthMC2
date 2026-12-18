import json, statistics as st, sys
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from evaluation.quality import _catalog
RDLogger.DisableLog("rdApp.*")

def load(path):
    rows = {}                                     # one label file line per oracle: merge per molecule
    for line in open(path):
        r = json.loads(line)
        row = rows.setdefault(r["smiles"], {"smiles": r["smiles"], "source": r.get("source"), "values": {}, "meta": {}})
        row["values"].update(r["values"])
        row["meta"].update(r.get("meta") or {})
    return list(rows.values())

alerts = {k: _catalog(k.upper()) for k in ("pains", "brenk")}
def props(smiles):
    m = Chem.MolFromSmiles(smiles)
    return dict(ha=m.GetNumHeavyAtoms(), mw=Descriptors.MolWt(m), qed=QED.qed(m),
                arom=rdMolDescriptors.CalcNumAromaticRings(m), rings=rdMolDescriptors.CalcNumRings(m),
                pains=alerts["pains"].HasMatch(m), brenk=alerts["brenk"].HasMatch(m),
                scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=m))

noml = load("data/buffers/her2/campaign_noml/labels.jsonl")
graph = load("data/buffers/her2/campaign_graph/labels.jsonl")
anchors = load("result/noml/anchors.jsonl")
slc = lambda r: (r.get("meta") or {}).get("slice")
groups = {
    "no-learning: search results": [r for r in noml if slc(r) == "result"],
    "no-learning: all": noml,
    "graph random playouts": [r for r in graph if slc(r) == "bootstrap"],
    "graph surrogate-guided": [r for r in graph if slc(r) in ("top", "uncertain", "random")],
    "known HER2 binders": [r for r in anchors if r["source"] == "active"],
    "decoys": [r for r in anchors if r["source"] == "decoy"],
}
cache = {}
for name, rows in groups.items():
    rows = [r for r in rows if "genscore_mean" in r["values"]]
    groups[name] = [dict(r["values"], **cache.setdefault(r["smiles"], props(r["smiles"])), smiles=r["smiles"]) for r in rows]

mean = lambda v: sum(v) / len(v) if v else float("nan")
se = lambda v: st.stdev(v) / len(v) ** .5 if len(v) > 1 else float("nan")
print("| group | n | heavy atoms (median) | MW | GenScore | top-10 | best | Uni-Dock | SA | QED | arom rings | PAINS % | Brenk % | scaffolds/n |")
print("|---" * 14 + "|")
for name, g in groups.items():
    gs = sorted((x["genscore_mean"] for x in g), reverse=True)
    f = lambda k: mean([x[k] for x in g if k in x])
    print(f"| {name} | {len(g)} | {st.median(x['ha'] for x in g):.0f} | {f('mw'):.0f} | {mean(gs):.1f}±{se(gs):.1f} | {mean(gs[:10]):.1f} | {gs[0]:.1f} | "
          f"{f('unidock_affinity'):.2f} | {f('sa_score'):.2f} | {f('qed'):.2f} | {f('arom'):.2f} | {100*f('pains'):.0f} | {100*f('brenk'):.0f} | "
          f"{len({x['scaffold'] for x in g})/len(g):.2f} |")
bins = [(0, 15), (15, 18), (18, 21), (21, 25), (25, 30), (30, 35), (35, 40), (40, 99)]
for key, label in (("genscore_mean", "GenScore (higher better)"), ("unidock_affinity", "Uni-Dock kcal/mol (lower better)"), ("sa_score", "SA (lower easier)")):
    print(f"\n{label} by heavy atoms: mean (n)")
    print("| group | " + " | ".join(f"{a}-{b-1}" for a, b in bins) + " |")
    print("|---" * (len(bins) + 1) + "|")
    for name, g in groups.items():
        cells = []
        for a, b in bins:
            v = [x[key] for x in g if a <= x["ha"] < b and key in x]
            cells.append(f"{mean(v):.1f} ({len(v)})" if v else "-")
        print(f"| {name} | " + " | ".join(cells) + " |")
print("\nbest 10 no-learning molecules by GenScore")
for x in sorted(groups["no-learning: all"], key=lambda x: -x["genscore_mean"])[:10]:
    print(f"{x['genscore_mean']:.1f} {x['unidock_affinity']:.1f} SA {x['sa_score']:.1f} ha {x['ha']} {x['smiles']}")
print("\n10 random search results")
for x in groups["no-learning: search results"][:10]:
    print(f"{x['genscore_mean']:.1f} SA {x['sa_score']:.1f} ha {x['ha']} {x['smiles']}")

med = st.median(x["genscore_mean"] for x in groups["known HER2 binders"])
print(f"\nmolecules above the median known binder (GenScore {med:.1f})")
for name, g in groups.items():
    n = sum(x["genscore_mean"] > med for x in g)
    print(f"{name}: {n} of {len(g)} ({100 * n / len(g):.1f} %)")
