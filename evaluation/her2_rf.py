"""GNRPA guided by a random forest fitted on measured HER2 ligands; what do the generated molecules look like?

    python -m learning.trainer --config configs/her2_rf.yml            # fits the forest on the ChEMBL HER2 ligands
    python -m evaluation.her2_rf --config configs/her2_rf.yml          # searches + analysis -> result/her2_rf/

Stages (the searches are cached in `result/her2_rf/groups.json`, `--reuse` skips them):
  1. honest quality of the forest: cross-validation with whole Murcko scaffolds held out (the trainer's hash holdout keeps analogues
     of the training molecules on both sides and is optimistic);
  2. `--searches` independent GNRPA searches with the product reward forest x SA gate x QED (the config's `product` section), serial
     inside each worker, CPU only;
  3. the analysis of the harvested molecules next to controls: the prior's own playouts (no learning), the measured binders
     (pChEMBL >= `--potent`) and, when present, the molecules of another campaign's buffer (`--compare-buffer`):
     properties, diversity, closeness to the known ligands, chemical groups, the best molecules with their nearest known ligand.
Everything is judged by the forest itself and by fingerprint similarity; no docking or Boltz-2 is involved.
"""

import argparse
import json
import logging
import os
import random
import time

import numpy as np

from campaign.generate import random_playouts, run_search_groups
from learning.buffer import canonical
from learning.diversity import set_diversity
from learning.models import make_model
from learning.store import ModelStore
from search.base import setup_process
from settings.config import Config, find_config

logger = logging.getLogger(__name__)

# name -> SMARTS; the groups a HER2 / kinase chemist looks for, plus the usual suspects of the generator's output
GROUPS = {
    "4-anilinoquinazoline": "c1ccc2ncnc(Nc)c2c1",
    "4-anilinoquinoline(-3-carbonitrile)": "c1ccc2nccc(Nc)c2c1",
    "fused pyrimidine (any, aromatic)": "c1ncnc2c1[a][a][a]2",
    "pyrrolo/thieno-pyrimidine": "c1ncnc2c1cc[n,s]2",
    "pyrrolotriazine": "c1ncnn2cccc12",
    "aminopyrimidine": "[NX3;H1,H2]c1nccc[n]1",
    "aryl-NH-aryl": "c[NX3;H1]c",
    "3-Cl-4-F-aniline": "c1c(Cl)c(F)ccc1N",
    "halo-aryl": "c[F,Cl,Br,I]",
    "pyridine": "c1ccncc1",
    "triazine": "c1ncncn1",
    "nitrile": "C#N",
    "acrylamide": "C=CC(=O)N",
    "amide": "C(=O)[NX3]",
    "urea": "[NX3]C(=O)[NX3]",
    "sulfonamide": "S(=O)(=O)[NX3]",
    "ester": "[#6]C(=O)O[#6]",
    "nitro": "[N+](=O)[O-]",
    "carboxylic acid": "C(=O)[OH]",
    "alkyne": "C#C",
    "basic amine": "[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S);!$(N#*);!$(N=*)]([CX4])",
}


def _fp(mols):
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return [gen.GetFingerprint(m) for m in mols]


def _mols(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    keep, mols = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            keep.append(s)
            mols.append(m)
    return keep, mols


def scaffold_cv(config, table, folds=5, seed=0):
    """Spearman of the forest on molecules whose Murcko scaffold was not in the training folds (rows of `table`)."""
    from scipy.stats import spearmanr
    from sklearn.model_selection import GroupKFold
    smiles, y, groups = table["smiles"], np.array(table["pchembl"]), table["scaffold"]
    pred = np.full(len(y), np.nan)
    order = np.random.RandomState(seed).permutation(len(y))
    uniq = {g: i for i, g in enumerate(dict.fromkeys(groups[i] for i in order))}
    g = np.array([uniq[x] for x in groups])
    for train, test in GroupKFold(folds).split(smiles, y, g):
        model = make_model(config.surrogate).fit([smiles[i] for i in train], y[train], np.ones(len(train)))
        mean, _, valid = model.predict([smiles[i] for i in test])
        pred[test] = np.where(valid, mean, np.nan)
    ok = ~np.isnan(pred)
    heavy = np.array(table["heavy_atoms"], float)
    potent = y >= 7
    from sklearn.metrics import roc_auc_score
    return {"n": int(ok.sum()), "scaffolds": len(uniq), "spearman": float(spearmanr(y[ok], pred[ok])[0]),
            "spearman_heavy_atoms": float(spearmanr(y[ok], heavy[ok])[0]),
            "rmse": float(np.sqrt(np.mean((y[ok] - pred[ok]) ** 2))),
            "auroc_potent_ge7": float(roc_auc_score(potent[ok], pred[ok])),
            "pred_sd": float(np.nanstd(pred)), "label_sd": float(np.std(y))}


def markdown(df, index=True, digits=3):
    """A pipe table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    cell = lambda v: f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def reward_factor(x, worst, best, floor):
    return max(floor, min(1.0, max(0.0, (x - worst) / (best - worst))))


def describe_set(name, smiles, forest, config, binders, potent_fps, all_fps):
    """One row of properties / diversity / proximity for a set of molecules."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import QED, Descriptors
    from scoring.sa import sa_value
    smiles, mols = _mols(smiles)
    if not mols:
        return {"set": name, "n": 0}, None
    fps = _fp(mols)
    mean, std, valid = forest.predict(smiles)
    sa = np.array([sa_value(s) for s in smiles])
    qed = np.array([QED.qed(m) for m in mols])
    heavy = np.array([m.GetNumHeavyAtoms() for m in mols])
    nn_potent = np.array([max(DataStructs.BulkTanimotoSimilarity(f, potent_fps)) for f in fps])
    nn_all = np.array([max(DataStructs.BulkTanimotoSimilarity(f, all_fps)) for f in fps])
    div = set_diversity(smiles, sample=600)
    pc = config.product.components
    f = [reward_factor(mean[i] - config.surrogate.uncertainty_penalty * std[i], pc[0]["worst"], pc[0]["best"], config.product.floor)
         * reward_factor(sa[i], pc[1]["worst"], pc[1]["best"], config.product.floor)
         * reward_factor(qed[i], pc[2]["worst"], pc[2]["best"], config.product.floor) ** pc[2].get("weight", 1.0)
         for i in range(len(smiles))]
    q = lambda a, p: float(np.percentile(a, p))
    row = {"set": name, "n": len(smiles), "heavy_atoms_median": q(heavy, 50), "rf_pred_median": q(mean, 50), "rf_pred_p90": q(mean, 90),
           "rf_pred_ge7": float(np.mean(mean >= 7)), "rf_std_median": q(std, 50), "sa_median": q(sa, 50), "qed_median": q(qed, 50),
           "reward_median": q(np.array(f), 50), "internal_diversity": div.get("internal"), "scaffolds_per_molecule": div.get("scaffolds"),
           "top_scaffold_share": div.get("top_scaffold_share"), "nn_potent_median": q(nn_potent, 50), "nn_potent_ge0.4": float(np.mean(nn_potent >= 0.4)),
           "nn_potent_ge0.6": float(np.mean(nn_potent >= 0.6)), "nn_all_median": q(nn_all, 50),
           "novel_vs_all_lt0.4": float(np.mean(nn_all < 0.4))}
    patt = {g: Chem.MolFromSmarts(s) for g, s in GROUPS.items()}
    for g, p in patt.items():
        row["grp:" + g] = float(np.mean([m.HasSubstructMatch(p) for m in mols]))
    row["rings_mean"] = float(np.mean([Chem.rdMolDescriptors.CalcNumRings(m) for m in mols]))
    row["aromatic_rings_mean"] = float(np.mean([Chem.rdMolDescriptors.CalcNumAromaticRings(m) for m in mols]))
    detail = {"smiles": smiles, "rf": mean, "std": std, "sa": sa, "qed": qed, "heavy": heavy, "nn_potent": nn_potent, "nn_all": nn_all, "reward": np.array(f)}
    return row, detail


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--searches", type=int, default=48)
    ap.add_argument("--playouts", type=int, default=800, help="prior playouts of the control")
    ap.add_argument("--potent", type=float, default=7.0)
    ap.add_argument("--out", default="result/her2_rf")
    ap.add_argument("--reuse", action="store_true", help="reuse groups.json instead of running the searches")
    ap.add_argument("--compare-buffer", default="data/buffers/her2/campaign_sample_gnrpa_vq", help="a campaign buffer to compare with ('' = none)")
    ap.add_argument("--compare-column", default="binding_consensus")
    ap.add_argument("--compare-top", type=int, default=400)
    args = ap.parse_args()
    config = Config.from_yaml(find_config(args.config))
    os.makedirs(args.out, exist_ok=True)
    import pandas as pd
    table = pd.read_csv(config.surrogate.training_files[0]["path"]).to_dict("list")

    cv = scaffold_cv(config, table)
    logger.info("scaffold CV: %s", cv)
    json.dump(cv, open(os.path.join(args.out, "cv.json"), "w"), indent=1)

    groups_file = os.path.join(args.out, "groups.json")
    if args.reuse and os.path.exists(groups_file):
        groups = json.load(open(groups_file))
    else:
        start = time.time()
        groups, stats = run_search_groups(config, 0, args.searches, config.campaign.generation_workers)
        stats["wall_seconds"] = time.time() - start
        logger.info("searches: %s", stats)
        json.dump({"groups": groups, "stats": stats}, open(groups_file, "w"))
        groups = {"groups": groups, "stats": stats}
    stats, groups = groups["stats"], groups["groups"]

    setup_process(config)
    store = ModelStore(config.run_path(config.paths.model_dir))
    forest = store.load(store.latest())
    train_smiles = [canonical(s) or s for s in table["smiles"]]
    potent = [canonical(s) or s for s, p in zip(table["smiles"], table["pchembl"]) if p >= args.potent]
    _, all_mols = _mols(train_smiles)
    _, potent_mols = _mols(potent)
    all_fps, potent_fps = _fp(all_mols), _fp(potent_mols)

    searched = list(dict.fromkeys(s for g in groups for s in g))
    results_only = list(dict.fromkeys(g[0] for g in groups if g))
    random.seed(config.seed)
    prior, _ = random_playouts(config, args.playouts)
    sets = {"GNRPA + forest (all harvested)": searched, "GNRPA + forest (searches' results)": results_only,
            "prior playouts (no learning)": prior, f"known ligands pChEMBL >= {args.potent:g} (in-sample for the forest)": potent}
    if args.compare_buffer and os.path.exists(os.path.join(args.compare_buffer, "labels.jsonl")):
        rows = [json.loads(line) for line in open(os.path.join(args.compare_buffer, "labels.jsonl"))]
        scored = [(r["values"][args.compare_column], r["smiles"]) for r in rows if args.compare_column in r["values"]]
        top = [s for _, s in sorted(scored, reverse=True)[:args.compare_top]]
        sets[f"docking campaign run B, top {args.compare_top} by label"] = top
    table_rows, details = [], {}
    for name, smiles in sets.items():
        row, detail = describe_set(name, smiles, forest, config, table, potent_fps, all_fps)
        table_rows.append(row)
        details[name] = detail
        logger.info("%s: n=%d", name, row["n"])
    df = pd.DataFrame(table_rows).set_index("set")
    df.T.to_csv(os.path.join(args.out, "summary.csv"))

    # across searches: do independent searches meet in the same place?
    from rdkit import DataStructs
    per_search = []
    for g in groups:
        s, m = _mols(g)
        if len(m) >= 3:
            fps = _fp(m)
            sims = [DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]) for i in range(len(fps) - 1)]
            per_search.append(1 - float(np.mean(np.concatenate(sims))))
    firsts = [g[0] for g in groups if g]
    _, fm = _mols(firsts)
    ffps = _fp(fm)
    pair = np.concatenate([DataStructs.BulkTanimotoSimilarity(ffps[i], ffps[i + 1:]) for i in range(len(ffps) - 1)])

    # best molecules with their nearest known ligand
    d = details["GNRPA + forest (all harvested)"]
    order = np.argsort(-d["reward"])[:20]
    from rdkit import Chem
    best = []
    for i in order:
        m = Chem.MolFromSmiles(d["smiles"][i])
        sims = DataStructs.BulkTanimotoSimilarity(_fp([m])[0], all_fps)
        j = int(np.argmax(sims))
        best.append({"smiles": d["smiles"][i], "reward": float(d["reward"][i]), "rf_pchembl": float(d["rf"][i]), "rf_std": float(d["std"][i]),
                     "sa": float(d["sa"][i]), "qed": float(d["qed"][i]), "heavy": int(d["heavy"][i]), "nn_similarity": float(sims[j]),
                     "nn_smiles": train_smiles[j], "nn_pchembl": float(table["pchembl"][j])})
    pd.DataFrame(best).to_csv(os.path.join(args.out, "best.csv"), index=False)
    pd.DataFrame({k: v for k, v in details["GNRPA + forest (all harvested)"].items()}).to_csv(os.path.join(args.out, "generated.csv"), index=False)
    try:
        from rdkit.Chem import Draw
        mols = [Chem.MolFromSmiles(b["smiles"]) for b in best[:12]]
        legends = [f"rf {b['rf_pchembl']:.1f} sa {b['sa']:.1f} nn {b['nn_similarity']:.2f}" for b in best[:12]]
        Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(300, 240), legends=legends).save(os.path.join(args.out, "best.png"))
        nn = [Chem.MolFromSmiles(b["nn_smiles"]) for b in best[:12]]
        Draw.MolsToGridImage(nn, molsPerRow=4, subImgSize=(300, 240), legends=[f"nearest known, pChEMBL {b['nn_pchembl']:.1f}" for b in best[:12]]).save(
            os.path.join(args.out, "best_nearest_known.png"))
    except Exception as error:
        logger.warning("no picture: %s", error)

    with open(os.path.join(args.out, "report.md"), "w") as out:
        out.write("# GNRPA guided by a forest fitted on HER2 ligands\n\n")
        out.write(f"Training: {len(table['smiles'])} ChEMBL HER2 ligands; scaffold CV {cv}\n\n")
        out.write(f"Searches: {stats}\n\n")
        out.write(f"Mean diversity inside one search {np.mean(per_search):.3f}; between the {len(ffps)} searches' own results "
                  f"{1 - pair.mean():.3f} (share of result pairs with Tanimoto >= 0.5: {np.mean(pair >= 0.5):.3f})\n\n")
        out.write(markdown(df.T) + "\n\n## Best 20\n\n" + markdown(pd.DataFrame(best), index=False, digits=2) + "\n")
    print(df.T.to_string(float_format=lambda v: f"{v:.3f}"))
    print("inside-search diversity", np.mean(per_search), "between results", 1 - pair.mean(), "pairs>=0.5", np.mean(pair >= 0.5))


if __name__ == "__main__":
    main()
