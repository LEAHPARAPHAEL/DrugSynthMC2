# HER2 against PARP1 on generated molecules (Uni-Dock poses)

250 prior playouts, 250 molecules of the loop's last rounds (HER2 oracle), 40 binders, 40 decoys. z = score minus the prior's mean, over the prior's sd, per protein; contrast = z(HER2) - z(PARP1). Higher = better everywhere.

## 1. Mean raw score per set

| scorer | set | HER2 | PARP1 | HER2 - PARP1 |
|---|---|---|---|---|
| vina-type energy | binders | 9.41 | 10.14 | -0.72 |
| vina-type energy | decoys | 8.39 | 10.16 | -1.77 |
| vina-type energy | prior | 7.62 | 7.78 | -0.16 |
| vina-type energy | loop | 9.99 | 9.49 | +0.50 |
| CNN affinity | binders | 7.77 | 5.94 | +1.83 |
| CNN affinity | decoys | 6.84 | 5.83 | +1.01 |
| CNN affinity | prior | 5.30 | 4.80 | +0.50 |
| CNN affinity | loop | 7.14 | 5.86 | +1.29 |
| GenScore | binders | 53.95 | 20.92 | +33.03 |
| GenScore | decoys | 32.61 | 22.53 | +10.07 |
| GenScore | prior | 22.27 | 17.76 | +4.51 |
| GenScore | loop | 34.31 | 21.12 | +13.19 |
| consensus | binders | 0.60 | 0.13 | +0.47 |
| consensus | decoys | 0.31 | 0.15 | +0.16 |
| consensus | prior | 0.12 | 0.05 | +0.07 |
| consensus | loop | 0.34 | 0.14 | +0.21 |

## 2. Known molecules: does the contrast separate binders from decoys?

| scorer | HER2 AUROC | PARP1 AUROC | contrast AUROC | mean contrast binders | decoys |
|---|---|---|---|---|---|
| vina-type energy | 0.66 | 0.52 | 0.67 | -0.30 | -1.04 |
| CNN affinity | 0.80 | 0.53 | 0.69 | +0.81 | +0.16 |
| GenScore | 0.85 | 0.42 | 0.89 | +3.21 | +0.58 |
| consensus | 0.84 | 0.43 | 0.84 | +2.45 | +0.23 |

## 3. Generated molecules: what did the loop gain, and is it HER2-specific?

Gain = size-matched loop - prior, in prior sd. 'Higher on HER2' = share with contrast > 0. Spearman between the proteins inside the set. 'Top 10 % on HER2' = the loop molecules in the top tenth of the loop's own HER2 score: their mean z on HER2 and on PARP1.

| scorer | gain HER2 | gain PARP1 | gain contrast | higher on HER2: prior | loop | Spearman HER2 vs PARP1: prior | loop | top 10 % on HER2: z HER2 | z PARP1 |
|---|---|---|---|---|---|---|---|---|---|
| vina-type energy | +1.48 | +0.41 | +1.04 | 0.66 | 0.86 | 0.56 | 0.52 | +2.75 | +1.59 |
| CNN affinity | +0.78 | +0.55 | +0.26 | 0.48 | 0.66 | 0.62 | 0.18 | +2.25 | +1.18 |
| GenScore | +0.66 | +0.12 | +0.44 | 0.54 | 0.80 | 0.20 | 0.16 | +2.75 | +0.52 |
| consensus | +0.83 | +0.51 | +0.30 | 0.36 | 0.65 | 0.47 | 0.19 | +2.79 | +1.27 |

Heavy atoms (mean): binders 36.8, decoys 34.7, prior 20.9, loop 24.6.

