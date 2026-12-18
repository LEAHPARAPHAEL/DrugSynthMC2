# DUD-E androgen receptor: actives versus property-matched decoys (BALM file: pred_balm_full.csv)

AUROC for ranking actives above decoys (0.5 = chance). Last column: actives among the best-scored tenth of the molecules (by chance: the actives' share of the set).

| score | molecules | AUROC | actives in the top tenth |
|---|---|---|---|
| BALM pKd | 2269 (269 actives) | 0.49 [+0.46, +0.52] | 14 of 226 |
| heavy atoms (control) | 2269 (269 actives) | 0.66 [+0.63, +0.69] | 39 of 226 |
| molecular weight (control) | 2269 (269 actives) | 0.54 [+0.50, +0.58] | 29 of 226 |
| logP (control) | 2269 (269 actives) | 0.51 [+0.48, +0.55] | 29 of 226 |

6 of 2269 benchmark molecules (6 actives) appear in BALM's released BindingDB subset (same connectivity; only a lower bound on what it saw in training).