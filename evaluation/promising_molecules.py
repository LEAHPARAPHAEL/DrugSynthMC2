"""One registry of the molecules of every campaign run that could genuinely be kinase / HER2 binders (CPU, a few minutes).

    PYTHONPATH=. .venv/bin/python evaluation/promising_molecules.py [--per-run 150] [--boltz-min 0.45]

Candidates: per run the best `--per-run` molecules by `binding_consensus` (docking chain), every molecule with a Boltz-2 probability >= `--boltz-min`
(buffers and `result/boltz_formulas/molecules.csv`). Boltz-2 labels given later to `needs_boltz` molecules (`result/boltz_ablate_nb/results.csv`) are merged too. Labels of one molecule from different runs are merged (first non-empty value; `runs` lists the origins).
Writes `result/promising_molecules/promising.csv` (tracked in git, so a new session finds it without the buffers) and `promising.md` (the shortlist).

Columns: smiles, runs, first_run, first_round, the raw labels (boltz2_prob, binding_consensus, genscore_mean, unidock_affinity, unidock_cnn_affinity, sa_score, qed),
heavy_atoms, n_nitro, alerts (PAINS + Brenk), tags (the structural flags), nearest_chembl_her2 (Tanimoto ECFP4 and the pChEMBL of that ligand), `shortlist`, `notes`.
`needs_boltz` = shortlist, consensus >= 0.5, no Boltz-2 label, <= 1 alert, no nitro, not a known ligand: label these next (Tier 1 can only hold molecules that have BOTH labels, which favours the Boltz-labelled run). `tier` 1 = shortlist AND both teachers say binder (Boltz-2 >= 0.5 and consensus >= 0.3) AND not a rediscovered known ligand (`known_ligand` = ECFP4 Tanimoto >= 0.9 to a ChEMBL HER2 ligand, mostly
the forest runs); 2 = shortlist only; 3 = the rest. `notes` is hand-written (never overwritten: a rerun keeps the notes of molecules already in the file, and the az_* columns written by `evaluation/promising_aizynth.py`). `shortlist` = hinge-like donor / acceptor pair, <= 1 nitro,
18-40 heavy atoms, SA <= 4.5, no acyl-urea chain, and a label that says binder (consensus >= 0.3 or Boltz-2 >= 0.5). It is a filter on STRUCTURE and LABELS, not a
verdict: the labels are proxies (`EXPERIMENTS.md` 3.22-3.29) and nothing here has been confirmed by an experiment.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

RDLogger.DisableLog("rdApp.*")
OUT = "result/promising_molecules"
LABELS = ["boltz2_prob", "binding_consensus", "genscore_mean", "unidock_affinity", "unidock_cnn_affinity", "sa_score", "qed"]
SMARTS = {
    "hinge_amino_azine": "[nX2]:c-[NX3;H1,H2]",             # ring N next to a carbon with NH / NH2: the donor-acceptor pair of a kinase hinge binder
    "hinge_nH_azole": "[nX2]:[nH,$(c:[nH])]",
    "anilino_azine": "[nX2]:c-[NH]-c1ccccc1",              # 2-anilino-pyrimidine / -quinazoline type
    "acylurea_chain": "C(=O)NC(=O)N",
    "polyacyl_chain": "C(=O)NC(=O)C(=O)",
    "nitro": "[N+](=O)[O-]",
}


def build(per_run, boltz_min):
    labels = {}
    for path in sorted(glob.glob("data/buffers/*/*/labels.jsonl")):
        run = path.split("/")[-2]
        rows = [json.loads(line) for line in open(path)]
        mine = [(r["smiles"], r["round"], r["values"]) for r in rows]
        by_consensus = sorted((m for m in mine if m[2].get("binding_consensus") is not None), key=lambda m: -m[2]["binding_consensus"])[:per_run]
        by_boltz = [m for m in mine if (m[2].get("boltz2_prob") or 0) >= boltz_min]
        for smi, rnd, v in by_consensus + by_boltz:
            e = labels.setdefault(smi, {"runs": [], "first_round": rnd, "first_run": run})
            if run not in e["runs"]:
                e["runs"].append(run)
            for k in LABELS:
                if e.get(k) is None and v.get(k) is not None:
                    e[k] = v[k]
    return labels


def add_boltz_files(labels, boltz_min):
    p = "result/boltz_formulas/molecules.csv"
    if not os.path.exists(p):
        return
    for r in pd.read_csv(p).itertuples():
        if r.prob >= boltz_min:
            e = labels.setdefault(r.smiles, {"runs": [str(r.source)], "first_round": None, "first_run": str(r.source)})
            for k, v in (("boltz2_prob", r.prob), ("genscore_mean", r.genscore_mean), ("unidock_affinity", r.unidock_affinity), ("unidock_cnn_affinity", r.unidock_cnn_affinity), ("sa_score", r.sa), ("qed", r.qed)):
                if e.get(k) is None and v == v:
                    e[k] = v


def add_late_labels(labels):
    """Boltz-2 labels given afterwards to registry molecules (`boltz_ablate.py select_nb` + `run aff1_rec1_s50@her2_noMSA`, `result/boltz_ablate_nb/`)."""
    p = "result/boltz_ablate_nb/results.csv"
    if not os.path.exists(p):
        return
    r = pd.read_csv(p)
    for x in r[r.condition == "aff1_rec1_s50@her2_noMSA"].dropna(subset=["prob"]).itertuples():
        if x.smiles in labels and labels[x.smiles].get("boltz2_prob") is None:
            labels[x.smiles]["boltz2_prob"] = x.prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-run", type=int, default=150)
    ap.add_argument("--boltz-min", type=float, default=0.45)
    a = ap.parse_args()
    labels = build(a.per_run, a.boltz_min)
    add_boltz_files(labels, a.boltz_min)
    add_late_labels(labels)
    from scoring.sa import sa_value
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    catalog = FilterCatalog(params)
    pats = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    known = pd.read_csv("result/docking_audit/her2_enrichment/chembl_her2.csv").dropna(subset=["smiles"]).drop_duplicates("smiles")
    kfp = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in known.smiles]
    rows = []
    for smi, e in labels.items():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        tags = [k for k in ("hinge_amino_azine", "hinge_nH_azole", "anilino_azine", "acylurea_chain", "polyacyl_chain") if mol.HasSubstructMatch(pats[k])]
        n_nitro = len(mol.GetSubstructMatches(pats["nitro"]))
        sa = e.get("sa_score")
        sa = sa if sa is not None else sa_value(smi)
        sims = DataStructs.BulkTanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048), kfp)
        i = int(np.argmax(sims))
        ha = mol.GetNumHeavyAtoms()
        binder = (e.get("binding_consensus") or 0) >= 0.3 or (e.get("boltz2_prob") or 0) >= 0.5
        hinge = "hinge_amino_azine" in tags or "hinge_nH_azole" in tags
        rows.append({"smiles": smi, "runs": ";".join(e["runs"]), "first_run": e["first_run"], "first_round": e["first_round"],
                     **{k: e.get(k) for k in LABELS}, "sa_score": sa, "heavy_atoms": ha, "n_nitro": n_nitro, "alerts": len(catalog.GetMatches(mol)),
                     "tags": ";".join(tags), "nearest_chembl_her2": f"{sims[i]:.2f} (pChEMBL {known.pchembl.iloc[i]:.1f})", "known_ligand": bool(sims[i] >= 0.9),
                     "shortlist": bool(hinge and n_nitro <= 1 and 18 <= ha <= 40 and sa <= 4.5 and "acylurea_chain" not in tags and "polyacyl_chain" not in tags and binder)})
    df = pd.DataFrame(rows)
    both = (df.boltz2_prob.fillna(0) >= 0.5) & (df.binding_consensus.fillna(0) >= 0.3)
    df["needs_boltz"] = df.shortlist & ~df.known_ligand & df.boltz2_prob.isna() & (df.binding_consensus >= 0.5) & (df.alerts <= 1) & (df.n_nitro == 0)   # strong on the docking chain, no Boltz-2 label yet
    df["tier"] = np.where(df.shortlist & both & ~df.known_ligand, 1, np.where(df.shortlist, 2, 3))
    path = os.path.join(OUT, "promising.csv")
    os.makedirs(OUT, exist_ok=True)
    df["notes"] = ""
    if os.path.exists(path):
        old = pd.read_csv(path).dropna(subset=["notes"]).set_index("smiles").notes
        df["notes"] = df.smiles.map(old).fillna("")
        prev = pd.read_csv(path).drop_duplicates("smiles").set_index("smiles")
        for c in [c for c in prev.columns if c.startswith("az_")]:                 # AiZynthFinder columns of `promising_aizynth.py` stay
            df[c] = df.smiles.map(prev[c])
        kept = pd.read_csv(path)
        kept = kept[kept.notes.notna() & ~kept.smiles.isin(df.smiles)]          # an annotated molecule never drops out of the file
        df = pd.concat([df, kept], ignore_index=True)
    df = df.sort_values(["tier", "boltz2_prob", "binding_consensus"], ascending=[True, False, False], na_position="last")
    df.to_csv(path, index=False)
    s = df[df.tier == 1]
    with open(os.path.join(OUT, "promising.md"), "w") as f:
        f.write(f"# Promising molecules ({len(df)} candidates, {int(df.shortlist.sum())} on the shortlist, {len(s)} of tier 1)\n\nSee the docstring of `evaluation/promising_molecules.py` for the criteria. Labels are proxies; nothing is confirmed.\n\n")
        cols = ["smiles", "first_run", "boltz2_prob", "binding_consensus", "heavy_atoms", "alerts", "nearest_chembl_her2"]
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in s[cols].head(60).round(2).itertuples(index=False):
            f.write("| " + " | ".join("" if x != x else str(x) for x in r) + " |\n")
    print(len(df), "candidates,", int(df.shortlist.sum()), "on the shortlist,", len(s), "of tier 1:", s.first_run.value_counts().to_dict())


if __name__ == "__main__":
    main()
