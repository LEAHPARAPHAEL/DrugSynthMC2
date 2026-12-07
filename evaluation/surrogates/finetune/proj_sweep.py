"""Learning-rate sweep of the projection-only variant (seed 0, all ligands): env-balm, python evaluation/surrogates/finetune/proj_sweep.py."""
import sys, os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "evaluation", "surrogates"))
from evaluation.surrogates.finetune import run as R, data as D
import torch
ctx = R.Context("cuda")
rows = D.load_ligands(os.path.join(ROOT, "result/surrogates/finetune/ar_ligands.csv"))
train, val, test = D.split(rows, 0)
ts = [r["smiles"] for r in test]; y = np.array([r["pchembl"] for r in test])
rk = R.rankdata
def rho(p): return float(np.corrcoef(rk(np.asarray(p)), rk(y))[0, 1])
zero = ctx.make("balm_ft", 0)
print("zero-shot rho %.3f, mean pred %.2f vs mean y %.2f" % (rho(ctx.predict(zero, ts)), ctx.predict(zero, ts).mean(), y.mean()), flush=True)
for lr in (1e-3, 1e-2, 3e-2, 1e-1):
    R.LR["balm_proj"] = (0.0, lr)
    net = ctx.make("balm_proj", 0)
    ep, sec = ctx.fit(net, "balm_proj", ([r["smiles"] for r in train], [r["pchembl"] for r in train]),
                      ([r["smiles"] for r in val], [r["pchembl"] for r in val]), 0, max_epochs=150, patience=20)
    pv = ctx.predict(net, [r["smiles"] for r in val]); pt = ctx.predict(net, ts)
    yv = np.array([r["pchembl"] for r in val])
    print("lr %g: best epoch %d  val rho %.3f  test rho %.3f  mean pred %.2f  pred sd %.2f (y sd %.2f)" % (
        lr, ep, float(np.corrcoef(rk(pv), rk(yv))[0, 1]), rho(pt), pt.mean(), pt.std(), y.std()), flush=True)
