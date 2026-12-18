# DUD-E androgen receptor: actives versus property-matched decoys (BALM file: pred_balm_full.csv)

AUROC for ranking actives above decoys (0.5 = chance). Last column: actives among the best-scored tenth of the molecules (by chance: the actives' share of the set).

| score | molecules | AUROC | actives in the top tenth |
|---|---|---|---|
| BALM pKd | 80 (40 actives) | 0.44 [+0.31, +0.57] | 3 of 8 |
| Vina (-affinity) | 79 (40 actives) | 0.58 [+0.44, +0.70] | 6 of 7 |
| BALM pKd (same molecules as Vina) | 79 (40 actives) | 0.45 [+0.33, +0.57] | 3 of 7 |
| heavy atoms (control) | 80 (40 actives) | 0.63 [+0.51, +0.75] | 6 of 8 |
| molecular weight (control) | 80 (40 actives) | 0.52 [+0.39, +0.65] | 7 of 8 |
| logP (control) | 80 (40 actives) | 0.43 [+0.30, +0.57] | 7 of 8 |

Vina gave a positive (unfavourable) affinity to 26 of 79 molecules.

0 of 80 benchmark molecules (0 actives) appear in BALM's released BindingDB subset (same connectivity; only a lower bound on what it saw in training).