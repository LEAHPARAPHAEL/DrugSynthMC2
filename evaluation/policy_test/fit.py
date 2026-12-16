"""Advantage-weighted log-likelihood fit of the three policy tables on replayed molecules (diagonal Newton steps, L2 to the prior)."""
import pickle, sys, math, numpy as np
sys.path.insert(0, "/home/raph/dsmc")
from rdkit import Chem
D = "/tmp/claude-1000/s/330552616342/scratchpad/ptest/"

def load():
    data = pickle.load(open(D + "replays.pkl", "rb"))
    smiles = sorted(data)
    r = np.array([data[s][0] for s in smiles])
    ha = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles])
    return smiles, r, ha, [data[s][1] for s in smiles]

def size_baseline(r, ha, half=2):
    """mean reward of the molecules within +-half heavy atoms (the size effect of the oracle)."""
    return np.array([r[np.abs(ha - h) <= half].mean() for h in ha])

def advantages(kind, r, ha):
    if kind == "raw":
        a = r - r.mean()
    else:
        a = r - size_baseline(r, ha)
    a = a / a.std()
    if kind == "elite":                       # cross-entropy method: top 15 % of the size-adjusted residual, weight 1, nothing else
        thr = np.quantile(a, 0.85)
        return (a >= thr).astype(float)
    return np.clip(a, -3, 3)

class Flat:
    """All steps with >= 2 legal moves of the selected molecules as flat arrays."""
    def __init__(self, mols, adv, ids):
        self.g, self.c, self.f, self.beta, self.seg, self.ch, self.A, self.mol = [], [], [], [], [], [], [], []
        pos = 0
        for m, (ev, a) in enumerate(zip(mols, adv)):
            for codes, beta, chosen in ev:
                n = len(codes)
                if n < 2: continue
                for t, tab in enumerate((self.g, self.c, self.f)):
                    tab.extend(ids[t].setdefault(code[t], len(ids[t])) for code in codes)
                self.beta.extend(beta); self.seg.append(pos); self.ch.append(pos + chosen); self.A.append(a); self.mol.append(m)
                pos += n
        self.g, self.c, self.f = (np.array(x, dtype=np.int64) for x in (self.g, self.c, self.f))
        self.beta = np.array(self.beta); self.seg = np.array(self.seg); self.ch = np.array(self.ch); self.A = np.array(self.A)
        self.n = len(self.beta)
        self.step_of = np.repeat(np.arange(len(self.seg)), np.diff(np.append(self.seg, self.n)))

    def probs(self, w):
        z = self.beta + w[0][self.g] + w[1][self.c] + w[2][self.f]
        top = np.maximum.reduceat(z, self.seg)
        e = np.exp(z - top[self.step_of])
        s = np.add.reduceat(e, self.seg)
        return e / s[self.step_of], z, top, s

    def objective(self, w, nmol):
        p, z, top, s = self.probs(w)
        logp = z[self.ch] - top - np.log(s)
        return float((self.A * logp).sum() / nmol)

def fit(train, w, lam, iters, eta, sizes, test=None, nmol_tr=1, nmol_te=1, log=None):
    best = (-1e9, None, 0)
    for it in range(iters):
        p, *_ = train.probs(w)
        onehot = np.zeros(train.n); onehot[train.ch] = 1.0
        resid = (onehot - p) * train.A[train.step_of]
        hess = np.abs(train.A[train.step_of]) * p * (1 - p)
        for t, idx in enumerate((train.g, train.c, train.f)):
            grad = np.bincount(idx, resid, sizes[t]) - lam * w[t]
            h = np.bincount(idx, hess, sizes[t]) + lam
            w[t] = np.clip(w[t] + eta * grad / h, -3, 3)
        if test is not None:
            j = test.objective(w, nmol_te)
            if log is not None: log.append((it + 1, train.objective(w, nmol_tr), j))
            if j > best[0]: best = (j, [x.copy() for x in w], it + 1)
    return best

def main():
    smiles, r, ha, events = load()
    print(len(smiles), "molecules; reward mean", r.mean().round(1), "sd", r.std().round(1), "corr(size) ", np.corrcoef(r, ha)[0, 1].round(2))
    rng = np.random.default_rng(0)
    split = rng.random(len(smiles)) < 0.8
    out = {}
    for kind in ("adv", "raw", "elite"):
        adv = advantages(kind, r, ha)
        ids = ({}, {}, {})
        tr_idx, te_idx = np.where(split)[0], np.where(~split)[0]
        train = Flat([events[i] for i in tr_idx], adv[tr_idx], ids)
        test = Flat([events[i] for i in te_idx], adv[te_idx], ids)
        sizes = [len(x) for x in ids]
        print(f"\n[{kind}] steps train {len(train.seg)} test {len(test.seg)}; keys {sizes}")
        res = []
        for lam in (1.0, 5.0, 25.0):
            w = [np.zeros(n) for n in sizes]
            log = []
            j, wb, it = fit(train, w, lam, 40, 0.5, sizes, test, len(tr_idx), len(te_idx), log)
            print(f"  lam {lam:5.1f}: held-out J0 {test.objective([np.zeros(n) for n in sizes], len(te_idx)):+.4f} best {j:+.4f} at iter {it}; train at end {log[-1][1]:+.4f}")
            res.append((j, lam, it))
        j, lam, it = max(res)
        # refit on everything with the chosen lam / iterations
        ids2 = ({}, {}, {})
        allf = Flat(events, adv, ids2)
        sizes2 = [len(x) for x in ids2]
        w = [np.zeros(n) for n in sizes2]
        fit(allf, w, lam, it, 0.5, sizes2)
        tables = tuple({k: float(w[t][i]) for k, i in ids2[t].items() if abs(w[t][i]) > 1e-9} for t in range(3))
        out[kind] = tables
        print(f"  chosen lam {lam} iters {it}; nonzero entries {[len(x) for x in tables]}; max |w| {max(abs(v) for t in tables for v in t.values()):.2f}")
        top = sorted(tables[0].items(), key=lambda kv: -kv[1])[:4] + sorted(tables[0].items(), key=lambda kv: kv[1])[:4]
        for k, v in top: print("    global", round(v, 2), str(k)[:80])
    pickle.dump(out, open(D + "policies.pkl", "wb"))

main()
