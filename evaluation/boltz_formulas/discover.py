"""Formula discovery: which small product formula of cheap quantities tracks the Boltz-2 binder probability on molecules the generator makes?

    PYTHONPATH=. .venv/bin/python evaluation/boltz_formulas/discover.py [OUT_DIR]

Family (the form the search's `product` scorer already evaluates): F(x) = prod_i max(floor, clip((s_i x_i - lo_i) / (hi_i - lo_i), 0, 1)) ** w_i
over at most `MAX_TERMS` features (oracle columns, SA, QED, heavy atoms and RDKit descriptors; sign s_i, bounds from the training quantiles,
exponent w_i in {0.5, 1, 2}). Greedy forward selection with a parsimony penalty per term; fitness on the training molecules =
0.7 x Spearman(F, Boltz-2) over the generated molecules + 0.3 x (2 AUROC - 1) of the benchmark's binders against decoys.
The estimate that matters is NESTED: the selection runs inside each training fold of grouped cross-validation (whole ECFP4 clusters at Tanimoto 0.6 held
out; and leave-one-source-out), and the formula is scored on the held-out molecules only. Comparators on the same folds: the formulas of the campaign
configs, the hand formula of the first study (strict SA gate x Vina-type energy), ridge, a forest on the molecule alone (descriptors + SA + QED +
ECFP4, usable as an objective), and a monotone boosted model on the same cheap quantities.
Outputs: report.md, folds.csv (per outer fold and method), formulas.csv (the formula chosen in every fold), final.json (the formula fitted on all labels).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluation.boltz_formulas.labels import load

warnings.filterwarnings("ignore")
MAX_TERMS, PARSIMONY, FLOOR = 4, 0.01, 0.05
EXPONENTS = (0.5, 1.0, 2.0)
LOW_Q, HIGH_Q = (0, 10, 25, 40), (60, 75, 90, 100)
# feature -> allowed signs (+1: larger is better)
ORACLE = {"genscore_mean": (1,), "unidock_cnn_affinity": (1,), "unidock_cnn_score": (1,), "unidock_affinity": (-1,), "sa": (-1,), "qed": (1,)}
DESCRIPTORS = {"heavy_atoms": (1, -1), "logp": (1, -1), "tpsa": (1, -1), "hbd": (1, -1), "hba": (1, -1), "rotb": (1, -1), "arom_rings": (1, -1),
               "rings": (1, -1), "fsp3": (1, -1), "n_n": (1, -1), "n_o": (1, -1), "n_hal": (1, -1), "n_s": (1, -1), "n_arom_n": (1, -1), "n_nh": (1, -1)}


def descriptors(m):
    n = lambda f: sum(f(a) for a in m.GetAtoms())
    return {"logp": Descriptors.MolLogP(m), "tpsa": rdMolDescriptors.CalcTPSA(m), "hbd": rdMolDescriptors.CalcNumHBD(m),
            "hba": rdMolDescriptors.CalcNumHBA(m), "rotb": rdMolDescriptors.CalcNumRotatableBonds(m),
            "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m), "rings": rdMolDescriptors.CalcNumRings(m), "fsp3": rdMolDescriptors.CalcFractionCSP3(m),
            "n_n": n(lambda a: a.GetSymbol() == "N"), "n_o": n(lambda a: a.GetSymbol() == "O"), "n_hal": n(lambda a: a.GetSymbol() in ("F", "Cl", "Br")),
            "n_s": n(lambda a: a.GetSymbol() == "S"), "n_arom_n": n(lambda a: a.GetSymbol() == "N" and a.GetIsAromatic() and a.GetTotalNumHs() == 0),
            "n_nh": n(lambda a: a.GetSymbol() == "N" and a.GetTotalNumHs() > 0)}


class Term:
    def __init__(self, feature, sign, lo, hi, weight):
        self.feature, self.sign, self.lo, self.hi, self.weight = feature, sign, float(lo), float(hi), weight

    def value(self, X):
        t = np.clip((self.sign * X[self.feature].to_numpy(float) - self.lo) / (self.hi - self.lo), 0.0, 1.0)
        return np.maximum(FLOOR, t) ** self.weight

    def __str__(self):
        a, b = (self.lo * self.sign, self.hi * self.sign)
        direction = "rises" if self.sign > 0 else "falls"
        w = "" if self.weight == 1 else f"^{self.weight:g}"
        return f"[{self.feature} {direction} from {min(a, b):.3g} (0) to {max(a, b):.3g} (1)]{w}" if self.sign > 0 else \
               f"[{self.feature} {direction} from {max(a, b):.3g} (0) to {min(a, b):.3g} (1)]{w}"

    def to_json(self):
        return {"feature": self.feature, "sign": self.sign, "lo": self.lo, "hi": self.hi, "weight": self.weight}


def formula_value(terms, X):
    v = np.ones(len(X))
    for t in terms:
        v = v * t.value(X)
    return v


def fitness(f, y, gen, active_mask, active):
    rho = spearmanr(f[gen], y[gen])[0] if gen.sum() > 3 and np.ptp(f[gen]) > 0 else 0.0
    auc = roc_auc_score(active[active_mask], f[active_mask]) if active_mask.sum() > 3 and len(set(active[active_mask])) == 2 and np.ptp(f[active_mask]) > 0 else 0.5
    return 0.7 * rho + 0.3 * (2 * auc - 1)


def candidate_terms(X, idx, features):
    out = []
    for feat, signs in features.items():
        for s in signs:
            v = s * X[feat].to_numpy(float)[idx]
            qs = {q: np.percentile(v, q) for q in set(LOW_Q) | set(HIGH_Q)}
            for lq in LOW_Q:
                for hq in HIGH_Q:
                    lo, hi = qs[lq], qs[hq]
                    if hi - lo < 1e-9:
                        continue
                    for w in EXPONENTS:
                        out.append(Term(feat, s, lo, hi, w))
    return out


def greedy(X, y, gen, active, idx, features):
    """Forward selection on the molecules `idx`; returns the terms and the training fitness trace."""
    Xi, yi, geni, acti = X.iloc[idx].reset_index(drop=True), y[idx], gen[idx], active[idx]
    amask = ~np.isnan(acti)
    cands = candidate_terms(X, idx, features)
    cache = {id(c): c.value(Xi) for c in cands}
    terms, current, best = [], np.ones(len(idx)), -1.0
    trace = []
    for _ in range(MAX_TERMS):
        pick, pick_fit = None, best + PARSIMONY
        used = {t.feature for t in terms}
        for c in cands:
            if c.feature in used:
                continue
            fit = fitness(current * cache[id(c)], yi, geni, amask, acti)
            if fit > pick_fit:
                pick, pick_fit = c, fit
        if pick is None:
            break
        terms.append(pick)
        current = current * cache[id(pick)]
        best = pick_fit
        trace.append(round(float(best), 3))
    return terms, trace


def clusters(fps, thr=0.6):
    lab = -np.ones(len(fps), int)
    n = 0
    for i in range(len(fps)):
        if lab[i] >= 0:
            continue
        lab[i] = n
        for j, s in enumerate(DataStructs.BulkTanimotoSimilarity(fps[i], fps)):
            if s >= thr and lab[j] < 0:
                lab[j] = n
        n += 1
    return lab


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "result/boltz_formulas_discover"
    os.makedirs(out, exist_ok=True)
    d = load()
    mols = [Chem.MolFromSmiles(s) for s in d.smiles]
    X = d[["genscore_mean", "unidock_cnn_affinity", "unidock_cnn_score", "unidock_affinity", "sa", "qed", "heavy_atoms"]].copy()
    D = pd.DataFrame([descriptors(m) for m in mols])
    for c in D:
        X[c] = D[c].to_numpy()
    features = {**ORACLE, **DESCRIPTORS}
    y = d.y.to_numpy(float)
    gen = d.group.str.startswith("gen:").to_numpy()
    active = d.active.to_numpy(float)
    size = d.heavy_atoms.to_numpy(float)
    print(f"{len(d)} labelled molecules, {gen.sum()} generated; sources {d[gen].group.value_counts().to_dict()}", flush=True)

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols]
    cl = clusters(fps)

    def scaffold_folds(rep, k=5):
        rng = np.random.RandomState(rep)
        fold_of = {c: i % k for i, c in enumerate(rng.permutation(cl.max() + 1))}
        f = np.array([fold_of[c] for c in cl])
        return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

    source_folds = [(np.where(d.group != g)[0], np.where(d.group == g)[0]) for g in sorted(d[gen].group.unique()) if (d.group == g).sum() >= 8]

    lin = lambda x, lo, hi: np.clip((x - lo) / (hi - lo), 0, 1)
    comparators = {
        "hand: strict SA gate x Vina-type": lambda Xd: lin(-Xd.sa.to_numpy(), -4.5, -2.0) * lin(-Xd.unidock_affinity.to_numpy(), 7.07, 11.53),
        "config vq: min(G,C,V) x strict SA x QED^0.5": lambda Xd: np.minimum.reduce([lin(Xd.genscore_mean.to_numpy(), 10, 80), lin(Xd.unidock_cnn_affinity.to_numpy(), 5, 9),
                                                                                      lin(-Xd.unidock_affinity.to_numpy(), 7.07, 11.53)])
        * lin(-Xd.sa.to_numpy(), -4.5, -2.0) * np.maximum(0.05, lin(Xd.qed.to_numpy(), 0.2, 0.4)) ** 0.5,
        "GenScore alone": lambda Xd: Xd.genscore_mean.to_numpy(),
        "-SA alone": lambda Xd: -Xd.sa.to_numpy(),
        "-Vina-type alone": lambda Xd: -Xd.unidock_affinity.to_numpy(),
    }
    def count_fp(m):
        v = np.zeros(1024)
        for k, n in AllChem.GetHashedMorganFingerprint(m, 2, nBits=1024).GetNonzeroElements().items():
            v[k] = n
        return v

    ecfp = np.array([count_fp(m) for m in mols])
    cheap = X[["sa", "qed", "heavy_atoms"] + list(D.columns)].to_numpy(float)
    models = {
        "ridge on oracle + descriptors": (lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))), X.to_numpy(float)),
        "forest on the molecule alone (desc + SA + QED + ECFP4)": (lambda: RandomForestRegressor(300, min_samples_leaf=3, max_features=0.4, n_jobs=3, random_state=0),
                                                                  np.hstack([cheap, ecfp])),
        "monotone boosting (oracle columns + SA + QED, signs fixed)": (
            lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=8, random_state=0,
                                                  monotonic_cst=[1, 1, 1, -1, -1, 1, 0]), X[["genscore_mean", "unidock_cnn_affinity", "unidock_cnn_score", "unidock_affinity", "sa", "qed", "heavy_atoms"]].to_numpy(float)),
    }

    def partial(p, t, mask):
        rp, rt, rs = (rankdata(v[mask]) for v in (p, t, size))
        res = lambda r: r - np.polyval(np.polyfit(rs, r, 1), rs)
        return spearmanr(res(rp), res(rt))[0]

    def top20(p, mask):
        k = max(3, int(0.2 * mask.sum()))
        idx = np.where(mask)[0]
        return float(np.mean(y[idx[np.argsort(-p[idx])[:k]]]))

    rows, chosen = [], []
    schemes = [("scaffold-cluster", scaffold_folds(r)) for r in range(4)] + [("leave-one-source-out", source_folds)]
    for scheme, folds in schemes:
        for fi, (tr, te) in enumerate(folds):
            terms, trace = greedy(X, y, gen, active, tr, features)
            preds = {"DISCOVERED (nested)": formula_value(terms, X.iloc[te].reset_index(drop=True))}
            for name, fn in comparators.items():
                preds[name] = fn(X.iloc[te])
            for name, (make, M) in models.items():
                preds[name] = make().fit(M[tr], y[tr]).predict(M[te])
            chosen.append({"scheme": scheme, "fold": fi, "n_train": len(tr), "formula": " x ".join(map(str, terms)), "trace": trace})
            g = gen[te]
            for name, p in preds.items():
                full = np.full(len(d), np.nan)
                full[te] = p
                m_all = np.zeros(len(d), bool)
                m_all[te] = g
                if g.sum() >= 5:
                    rows.append({"scheme": scheme, "fold": fi, "method": name, "rho": spearmanr(p[g], y[te][g])[0], "partial": partial(np.nan_to_num(full), y, m_all),
                                 "top20_y": top20(np.nan_to_num(full), m_all), "n_test": int(g.sum())})
            print(scheme, fi, "->", " x ".join(map(str, terms)), trace, flush=True)
    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(os.path.join(out, "folds.csv"), index=False)
    pd.DataFrame(chosen).to_csv(os.path.join(out, "formulas.csv"), index=False)

    # all-labels fit (for use; its own correlation is optimistic)
    allidx = np.arange(len(d))
    terms, trace = greedy(X, y, gen, active, allidx, features)
    f = formula_value(terms, X)
    amask = ~np.isnan(active)
    final = {"terms": [t.to_json() for t in terms], "trace": trace, "formula": " x ".join(map(str, terms)),
             "in_sample_rho_generated": float(spearmanr(f[gen], y[gen])[0]), "in_sample_auroc_benchmark": float(roc_auc_score(active[amask], f[amask])),
             "in_sample_partial": float(partial(f, y, gen)), "floor": FLOOR}
    json.dump(final, open(os.path.join(out, "final.json"), "w"), indent=1)

    summ = folds_df.groupby(["scheme", "method"]).agg(rho=("rho", "mean"), rho_sd=("rho", "std"), partial=("partial", "mean"), top20_y=("top20_y", "mean")).reset_index()
    order = list(dict.fromkeys(["DISCOVERED (nested)"] + list(comparators) + list(models)))
    lines = ["# Formula discovery against Boltz-2 (nested, held-out molecules only)\n", f"{len(d)} labelled molecules ({gen.sum()} generated). Folds: 4 x 5 scaffold-cluster folds "
             "(mean over all folds), and leave-one-source-out (one fold per run / selection group). Spearman on the GENERATED held-out molecules; `partial` = heavy atoms regressed out; "
             "`top20_y` = mean Boltz-2 probability of the held-out top 20 % by the method (generated molecules overall: "
             f"{y[gen].mean():.3f}).\n"]
    for scheme in ("scaffold-cluster", "leave-one-source-out"):
        lines += [f"\n## {scheme}\n", "| method | Spearman | sd over folds | size removed | top 20 % Boltz-2 |", "|---|---|---|---|---|"]
        s = summ[summ.scheme == scheme].set_index("method")
        for m in order:
            if m in s.index:
                lines.append(f"| {m} | {s.loc[m, 'rho']:.3f} | {s.loc[m, 'rho_sd']:.3f} | {s.loc[m, 'partial']:.3f} | {s.loc[m, 'top20_y']:.3f} |")
    lines += ["\n## Formula fitted on all labels (in-sample numbers are optimistic)\n", "`" + final["formula"] + "`\n",
              f"in-sample Spearman (generated) {final['in_sample_rho_generated']:.3f}, size removed {final['in_sample_partial']:.3f}, benchmark AUROC {final['in_sample_auroc_benchmark']:.3f}; "
              f"fitness trace {trace}\n", "\n## Terms chosen in the scaffold-cluster folds (how stable is the formula?)\n"]
    from collections import Counter
    cnt = Counter(f.split("[")[1].split(" ")[0] for c in chosen if c["scheme"] == "scaffold-cluster" for f in c["formula"].split(" x ") if "[" in f)
    n = sum(1 for c in chosen if c["scheme"] == "scaffold-cluster")
    lines += [f"- {k}: in {v} of {n} fits" for k, v in cnt.most_common()]
    open(os.path.join(out, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
