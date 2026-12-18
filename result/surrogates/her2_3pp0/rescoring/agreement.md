# Agreement of the scorers on the generator's molecules (HER2, 3PP0)

Molecules: GNINA CNN affinity: 149, GNINA Vina-type affinity: 149, GenScore (mean of 4 models): 149, PIGNet2 ensemble: 149, Uni-Dock Vina-type affinity: 149, Uni-Dock + GenScore (mean of 4 models): 149, Vina (search pipeline): 99, BALM pKd (zero-shot): 150, Boltz-2 binder probability: 50, heavy atoms: 150

## Spearman correlation (pairwise-complete molecules; * = 95 % bootstrap interval excludes 0)

| | GNINA CNN affinity | GNINA Vina-type affinity | GenScore (mean of 4 models) | PIGNet2 ensemble | Uni-Dock Vina-type affinity | Uni-Dock + GenScore (mean of 4 models) | Vina (search pipeline) | BALM pKd (zero-shot) | Boltz-2 binder probability | heavy atoms |
|---|---|---|---|---|---|---|---|---|---|---|
| **GNINA CNN affinity** | 1 | +0.74* (n=149) | +0.78* (n=149) | +0.41* (n=149) | +0.29* (n=149) | +0.50* (n=149) | +0.36* (n=99) | +0.25* (n=149) | +0.23 (n=50) | +0.57* (n=149) |
| **GNINA Vina-type affinity** | +0.74* (n=149) | 1 | +0.78* (n=149) | +0.59* (n=149) | +0.55* (n=149) | +0.45* (n=149) | +0.50* (n=99) | +0.17 (n=149) | +0.27* (n=50) | +0.29* (n=149) |
| **GenScore (mean of 4 models)** | +0.78* (n=149) | +0.78* (n=149) | 1 | +0.38* (n=149) | +0.26* (n=149) | +0.23* (n=149) | +0.22* (n=99) | +0.09 (n=149) | +0.34* (n=50) | +0.16 (n=149) |
| **PIGNet2 ensemble** | +0.41* (n=149) | +0.59* (n=149) | +0.38* (n=149) | 1 | +0.22* (n=149) | +0.40* (n=149) | +0.20 (n=99) | +0.13 (n=149) | -0.11 (n=50) | +0.38* (n=149) |
| **Uni-Dock Vina-type affinity** | +0.29* (n=149) | +0.55* (n=149) | +0.26* (n=149) | +0.22* (n=149) | 1 | +0.56* (n=149) | +0.94* (n=99) | +0.21* (n=149) | +0.27* (n=50) | +0.19* (n=149) |
| **Uni-Dock + GenScore (mean of 4 models)** | +0.50* (n=149) | +0.45* (n=149) | +0.23* (n=149) | +0.40* (n=149) | +0.56* (n=149) | 1 | +0.59* (n=99) | +0.36* (n=149) | +0.07 (n=50) | +0.61* (n=149) |
| **Vina (search pipeline)** | +0.36* (n=99) | +0.50* (n=99) | +0.22* (n=99) | +0.20 (n=99) | +0.94* (n=99) | +0.59* (n=99) | 1 | +0.24* (n=99) | +0.34* (n=34) | +0.30* (n=99) |
| **BALM pKd (zero-shot)** | +0.25* (n=149) | +0.17 (n=149) | +0.09 (n=149) | +0.13 (n=149) | +0.21* (n=149) | +0.36* (n=149) | +0.24* (n=99) | 1 | -0.16 (n=50) | +0.48* (n=150) |
| **Boltz-2 binder probability** | +0.23 (n=50) | +0.27* (n=50) | +0.34* (n=50) | -0.11 (n=50) | +0.27* (n=50) | +0.07 (n=50) | +0.34* (n=34) | -0.16 (n=50) | 1 | -0.12 (n=50) |
| **heavy atoms** | +0.57* (n=149) | +0.29* (n=149) | +0.16 (n=149) | +0.38* (n=149) | +0.19* (n=149) | +0.61* (n=149) | +0.30* (n=99) | +0.48* (n=150) | -0.12 (n=50) | 1 |

## Spearman with heavy atoms removed (rank-linear residuals of both scores)

| | GNINA CNN affinity | GNINA Vina-type affinity | GenScore (mean of 4 models) | PIGNet2 ensemble | Uni-Dock Vina-type affinity | Uni-Dock + GenScore (mean of 4 models) | Vina (search pipeline) | BALM pKd (zero-shot) | Boltz-2 binder probability |
|---|---|---|---|---|---|---|---|---|---|
| **GNINA CNN affinity** | 1 | +0.71* | +0.82* | +0.24* | +0.20* | +0.20* | +0.20 | -0.02 | +0.38* |
| **GNINA Vina-type affinity** | +0.71* | 1 | +0.77* | +0.54* | +0.51* | +0.34* | +0.43* | +0.06 | +0.37* |
| **GenScore (mean of 4 models)** | +0.82* | +0.77* | 1 | +0.36* | +0.24* | +0.16 | +0.20 | +0.03 | +0.40* |
| **PIGNet2 ensemble** | +0.24* | +0.54* | +0.36* | 1 | +0.16 | +0.19* | +0.11 | -0.03 | -0.04 |
| **Uni-Dock Vina-type affinity** | +0.20* | +0.51* | +0.24* | +0.16 | 1 | +0.55* | +0.94* | +0.15 | +0.35* |
| **Uni-Dock + GenScore (mean of 4 models)** | +0.20* | +0.34* | +0.16 | +0.19* | +0.55* | 1 | +0.51* | +0.09 | +0.23 |
| **Vina (search pipeline)** | +0.20 | +0.43* | +0.20 | +0.11 | +0.94* | +0.51* | 1 | +0.09 | +0.40* |
| **BALM pKd (zero-shot)** | -0.02 | +0.06 | +0.03 | -0.03 | +0.15 | +0.09 | +0.09 | 1 | -0.14 |
| **Boltz-2 binder probability** | +0.38* | +0.37* | +0.40* | -0.04 | +0.35* | +0.23 | +0.40* | -0.14 | 1 |

## Exploitation check: where do the other methods rank the molecules a method likes best?

For each method (rows) the top 10 molecules by that method; cell = their mean rank percentile under the method in the column (0.5 = unrelated, 1.0 = also the best, 0 = the worst), computed among the molecules both score.

| top by | GNINA CNN affinity | GNINA Vina-type affinity | GenScore (mean of 4 models) | PIGNet2 ensemble | Uni-Dock Vina-type affinity | Uni-Dock + GenScore (mean of 4 models) | Vina (search pipeline) | BALM pKd (zero-shot) | Boltz-2 binder probability | heavy atoms |
|---|---|---|---|---|---|---|---|---|---|---|
| **GNINA CNN affinity** | - | 0.76 | 0.84 | 0.72 | 0.52 | 0.84 | 0.59 | 0.63 | 0.66 | 0.85 |
| **GNINA Vina-type affinity** | 0.80 | - | 0.81 | 0.80 | 0.89 | 0.76 | 0.89 | 0.53 | 0.69 | 0.66 |
| **GenScore (mean of 4 models)** | 0.87 | 0.82 | - | 0.63 | 0.77 | 0.77 | 0.75 | 0.60 | 0.69 | 0.68 |
| **PIGNet2 ensemble** | 0.81 | 0.85 | 0.78 | - | 0.72 | 0.80 | 0.54 | 0.60 | 0.49 | 0.75 |
| **Uni-Dock Vina-type affinity** | 0.65 | 0.73 | 0.63 | 0.54 | - | 0.79 | 0.95 | 0.72 | 0.58 | 0.68 |
| **Uni-Dock + GenScore (mean of 4 models)** | 0.76 | 0.73 | 0.59 | 0.69 | 0.74 | - | 0.74 | 0.66 | 0.60 | 0.79 |
| **Vina (search pipeline)** | 0.69 | 0.75 | 0.56 | 0.54 | 0.95 | 0.81 | - | 0.74 | 0.62 | 0.70 |
| **BALM pKd (zero-shot)** | 0.52 | 0.49 | 0.48 | 0.51 | 0.58 | 0.62 | 0.61 | - | 0.41 | 0.62 |
| **Boltz-2 binder probability** | 0.66 | 0.66 | 0.69 | 0.64 | 0.58 | 0.50 | 0.56 | 0.51 | - | 0.52 |
| **heavy atoms** | 0.66 | 0.58 | 0.48 | 0.80 | 0.43 | 0.71 | 0.39 | 0.63 | 0.37 | - |

## Top-20 % overlap (share of a method's top fifth that another method also puts in its top fifth; chance 0.20)

| | GNINA CNN affinity | GNINA Vina-type affinity | GenScore (mean of 4 models) | PIGNet2 ensemble | Uni-Dock Vina-type affinity | Uni-Dock + GenScore (mean of 4 models) | Vina (search pipeline) | BALM pKd (zero-shot) | Boltz-2 binder probability | heavy atoms |
|---|---|---|---|---|---|---|---|---|---|---|
| **GNINA CNN affinity** | - | 0.47 | 0.67 | 0.43 | 0.27 | 0.43 | 0.45 | 0.17 | 0.40 | 0.43 |
| **GNINA Vina-type affinity** | 0.47 | - | 0.60 | 0.53 | 0.57 | 0.43 | 0.60 | 0.23 | 0.50 | 0.23 |
| **GenScore (mean of 4 models)** | 0.67 | 0.60 | - | 0.43 | 0.37 | 0.43 | 0.45 | 0.17 | 0.40 | 0.37 |
| **PIGNet2 ensemble** | 0.43 | 0.53 | 0.43 | - | 0.40 | 0.50 | 0.45 | 0.27 | 0.30 | 0.47 |
| **Uni-Dock Vina-type affinity** | 0.27 | 0.57 | 0.37 | 0.40 | - | 0.50 | 0.85 | 0.30 | 0.30 | 0.23 |
| **Uni-Dock + GenScore (mean of 4 models)** | 0.43 | 0.43 | 0.43 | 0.50 | 0.50 | - | 0.60 | 0.33 | 0.30 | 0.50 |
| **Vina (search pipeline)** | 0.45 | 0.60 | 0.45 | 0.45 | 0.85 | 0.60 | - | 0.30 | 0.29 | 0.35 |
| **BALM pKd (zero-shot)** | 0.17 | 0.23 | 0.17 | 0.27 | 0.30 | 0.33 | 0.30 | - | 0.20 | 0.30 |
| **Boltz-2 binder probability** | 0.40 | 0.50 | 0.40 | 0.30 | 0.30 | 0.30 | 0.29 | 0.20 | - | 0.10 |
| **heavy atoms** | 0.43 | 0.23 | 0.37 | 0.47 | 0.23 | 0.50 | 0.35 | 0.30 | 0.10 | - |

## Where the generator's molecules sit on each method's own scale

Medians of the 40 known binders and 40 decoys (same tools, same poses settings) and of the generator's molecules; the shares are of the generator's molecules scoring above the median decoy / above the median binder.

| method | median decoy | median binder | median generated | generated above median decoy | generated above median binder |
|---|---|---|---|---|---|
| GNINA CNN affinity | 7.28 | 8.09 | 6.25 | 0.17 | 0.00 |
| GNINA Vina-type affinity | 8.26 | 9.97 | 7.12 | 0.30 | 0.04 |
| GenScore (mean of 4 models) | 18.36 | 57.94 | 21.15 | 0.55 | 0.00 |
| PIGNet2 ensemble | 4.46 | 5.72 | 4.08 | 0.42 | 0.18 |
| Uni-Dock Vina-type affinity | 8.57 | 10.19 | 8.21 | 0.40 | 0.06 |
| Uni-Dock + GenScore (mean of 4 models) | 33.41 | 58.26 | 25.87 | 0.19 | 0.00 |
| Vina (search pipeline) | 9.61 | 10.30 | 8.02 | 0.18 | 0.09 |
| Boltz-2 binder probability | 0.10 | 0.54 | 0.10 | 0.50 | 0.00 |

Nearest-neighbour ECFP4 Tanimoto of the generator's molecules to the 140 known HER2 ligands of the benchmark (binders + weak): median 0.19, share above 0.4: 0.00.
