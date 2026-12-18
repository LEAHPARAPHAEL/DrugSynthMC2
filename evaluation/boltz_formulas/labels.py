"""All Boltz-2 labels with the columns of the campaign's oracle, one table (shared by the formula discovery).
`load()` -> DataFrame: smiles, y (Boltz-2 binder probability), group (benchmark | gen:<source>), active (1 / 0 for the benchmark's binders / decoys, NaN
otherwise), genscore_mean, unidock_cnn_affinity, unidock_cnn_score, unidock_affinity, sa, qed, heavy_atoms. Duplicates (by flat SMILES) are dropped.
Sources: result/boltz_formulas/molecules.csv (the 244 of the formula study), run B's batch + top 10, the coverage batch, the forest batch (if present)."""
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
COLS = ["genscore_mean", "unidock_cnn_affinity", "unidock_cnn_score", "unidock_affinity", "sa", "qed", "heavy_atoms"]


def flat(s):
    m = Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def _from_selection(sel_path, boltz_path, group, rename=None):
    """Boltz labels of `boltz_path` joined to the oracle columns of the selection file written with them."""
    try:
        sel = pd.read_csv(sel_path).rename(columns=rename or {}).set_index("smiles")
        b = pd.read_csv(boltz_path).dropna(subset=["boltz2_prob"])
    except FileNotFoundError:
        return pd.DataFrame()
    sel = sel[~sel.index.duplicated()]
    out = pd.DataFrame({"smiles": b.smiles, "y": b.boltz2_prob.to_numpy(), "group": group, "active": np.nan})
    for c in COLS:
        out[c] = b.smiles.map(sel[c]).to_numpy() if c in sel else np.nan
    return out.dropna(subset=COLS)


def load():
    a = pd.read_csv("result/boltz_formulas/molecules.csv")
    bench = a.source.str.startswith("benchmark")
    a["group"] = np.where(bench, "benchmark", "gen:" + a.source.str.replace("top10:campaign_", "top10:", regex=False))
    a["active"] = np.where(a.source == "benchmark:active", 1.0, np.where(a.source == "benchmark:decoy", 0.0, np.nan))
    a = a.rename(columns={"prob": "y"})[["smiles", "y", "group", "active"] + COLS]
    buf = {}
    for line in open("data/buffers/her2/campaign_sample_gnrpa_vq/labels.jsonl"):
        r = json.loads(line)
        buf.setdefault(r["smiles"], {}).update(r["values"])
    rows = []
    sel = pd.read_csv("result/boltz_run_B/selected.csv").set_index("smiles").group
    for path, group_of in (("result/boltz_run_B/boltz2.csv", lambda s: "gen:runB_" + sel.get(s, "top10")),
                           ("result/boltz_run_B/boltz2_top10.csv", lambda s: "gen:runB_top10")):
        for _, r in pd.read_csv(path).iterrows():
            v = buf.get(r.smiles)
            if v is None or pd.isna(r.boltz2_prob) or "unidock_cnn_score" not in v:
                continue
            rows.append({"smiles": r.smiles, "y": r.boltz2_prob, "group": group_of(r.smiles), "active": np.nan, "genscore_mean": v["genscore_mean"],
                         "unidock_cnn_affinity": v["unidock_cnn_affinity"], "unidock_cnn_score": v["unidock_cnn_score"],
                         "unidock_affinity": v["unidock_affinity"], "sa": v["sa_score"], "qed": v["qed"],
                         "heavy_atoms": Chem.MolFromSmiles(r.smiles).GetNumHeavyAtoms()})
    cov = _from_selection("result/boltz_coverage/selected.csv", "result/boltz_coverage/boltz2.csv", "gen:coverage", {"sa_score": "sa"})
    forest = _from_selection("result/her2_rf_label/boltz_selected.csv", "result/her2_rf_label/boltz2.csv", "gen:forest",
                             {"sa_score": "sa", "heavy": "heavy_atoms"})
    d = pd.concat([a, pd.DataFrame(rows), cov, forest], ignore_index=True)
    d["flat"] = d.smiles.map(flat)
    return d.drop_duplicates("flat").reset_index(drop=True)
