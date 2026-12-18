# Agreement of the scorers on the generator's molecules (HER2, 3PP0)

Molecules: GNINA CNN affinity: 149, GNINA Vina-type affinity: 149, GenScore (mean of 4 models): 149, PIGNet2 ensemble: 149, Uni-Dock Vina-type affinity: 149, Uni-Dock + GenScore (mean of 4 models): 149, Vina (search pipeline): 99, BALM pKd (zero-shot): 150, Boltz-2 binder probability: 50, heavy atoms: 150

## Spearman correlation (pairwise-complete molecules; * = 95 % bootstrap interval excludes 0)

| | GNINA CNN affinity | GNINA Vina-type affinity | GenScore (mean of 4 models) | PIGNet2 ensemble | Uni-Dock Vina-type affinity | Uni-Dock + GenScore (mean of 4 models) | Vina (search pipeline) | BALM pKd (zero-shot) | Boltz-2 binder probability | heavy atoms |
|---|---|---|---|---|---|---|---|---|---|---|
| **GNINA CNN affinity** | 1 | +0.30* (n=149) | +0.76* (n=149) | +0.01 (n=149) | +0.32* (n=149) | +0.61* (n=149) | +0.43* (n=99) | +0.43* (n=149) | +0.04 (n=50) | +0.85* (n=149) |
| **GNINA Vina-type affinity** | +0.30* (n=149) | 1 | +0.34* (n=149) | +0.71* (n=149) | +0.70* (n=149) | +0.39* (n=149) | +0.75* (n=99) | +0.17* (n=149) | +0.24 (n=50) | +0.10 (n=149) |
| **GenScore (mean of 4 models)** | +0.76* (n=149) | +0.34* (n=149) | 1 | +0.02 (n=149) | +0.33* (n=149) | +0.50* (n=149) | +0.44* (n=99) | +0.37* (n=149) | +0.10 (n=50) | +0.70* (n=149) |
| **PIGNet2 ensemble** | +0.01 (n=149) | +0.71* (n=149) | +0.02 (n=149) | 1 | +0.43* (n=149) | +0.16 (n=149) | +0.45* (n=99) | -0.03 (n=149) | +0.13 (n=50) | -0.12 (n=149) |
| **Uni-Dock Vina-type affinity** | +0.32* (n=149) | +0.70* (n=149) | +0.33* (n=149) | +0.43* (n=149) | 1 | +0.56* (n=149) | +0.94* (n=99) | +0.21* (n=149) | +0.27* (n=50) | +0.19* (n=149) |
| **Uni-Dock + GenScore (mean of 4 models)** | +0.61* (n=149) | +0.39* (n=149) | +0.50* (n=149) | +0.16 (n=149) | +0.56* (n=149) | 1 | +0.59* (n=99) | +0.36* (n=149) | +0.07 (n=50) | +0.61* (n=149) |
| **Vina (search pipeline)** | +0.43* (n=99) | +0.75* (n=99) | +0.44* (n=99) | +0.45* (n=99) | +0.94* (n=99) | +0.59* (n=99) | 1 | +0.24* (n=99) | +0.34* (n=34) | +0.30* (n=99) |
| **BALM pKd (zero-shot)** | +0.43* (n=149) | +0.17* (n=149) | +0.37* (n=149) | -0.03 (n=149) | +0.21* (n=149) | +0.36* (n=149) | +0.24* (n=99) | 1 | -0.16 (n=50) | +0.48* (n=150) |
| **Boltz-2 binder probability** | +0.04 (n=50) | +0.24 (n=50) | +0.10 (n=50) | +0.13 (n=50) | +0.27* (n=50) | +0.07 (n=50) | +0.34* (n=34) | -0.16 (n=50) | 1 | -0.12 (n=50) |
| **heavy atoms** | +0.85* (n=149) | +0.10 (n=149) | +0.70* (n=149) | -0.12 (n=149) | +0.19* (n=149) | +0.61* (n=149) | +0.30* (n=99) | +0.48* (n=150) | -0.12 (n=50) | 1 |

## Spearman with heavy atoms removed (rank-linear residuals of both scores)

| | GNINA CNN affinity | GNINA Vina-type affinity | GenScore (mean of 4 models) | PIGNet2 ensemble | Uni-Dock Vina-type affinity | Uni-Dock + GenScore (mean of 4 models) | Vina (search pipeline) | BALM pKd (zero-shot) | Boltz-2 binder probability |
|---|---|---|---|---|---|---|---|---|---|
| **GNINA CNN affinity** | 1 | +0.38* | +0.41* | +0.20* | +0.29* | +0.21* | +0.37* | +0.05 | +0.28 |
| **GNINA Vina-type affinity** | +0.38* | 1 | +0.37* | +0.73* | +0.69* | +0.39* | +0.75* | +0.15 | +0.27 |
| **GenScore (mean of 4 models)** | +0.41* | +0.37* | 1 | +0.16 | +0.28* | +0.18* | +0.36* | +0.09 | +0.29* |
| **PIGNet2 ensemble** | +0.20* | +0.73* | +0.16 | 1 | +0.45* | +0.26* | +0.53* | +0.04 | +0.13 |
| **Uni-Dock Vina-type affinity** | +0.29* | +0.69* | +0.28* | +0.45* | 1 | +0.55* | +0.94* | +0.15 | +0.35* |
| **Uni-Dock + GenScore (mean of 4 models)** | +0.21* | +0.39* | +0.18* | +0.26* | +0.55* | 1 | +0.51* | +0.09 | +0.23 |
| **Vina (search pipeline)** | +0.37* | +0.75* | +0.36* | +0.53* | +0.94* | +0.51* | 1 | +0.09 | +0.40* |
| **BALM pKd (zero-shot)** | +0.05 | +0.15 | +0.09 | +0.04 | +0.15 | +0.09 | +0.09 | 1 | -0.14 |
| **Boltz-2 binder probability** | +0.28 | +0.27 | +0.29* | +0.13 | +0.35* | +0.23 | +0.40* | -0.14 | 1 |

## Exploitation check: where do the other methods rank the molecules a method likes best?

For each method (rows) the top 10 molecules by that method; cell = their mean rank percentile under the method in the column (0.5 = unrelated, 1.0 = also the best, 0 = the worst), computed among the molecules both score.

| top by | GNINA CNN affinity | GNINA Vina-type affinity | GenScore (mean of 4 models) | PIGNet2 ensemble | Uni-Dock Vina-type affinity | Uni-Dock + GenScore (mean of 4 models) | Vina (search pipeline) | BALM pKd (zero-shot) | Boltz-2 binder probability | heavy atoms |
|---|---|---|---|---|---|---|---|---|---|---|
| **GNINA CNN affinity** | - | 0.62 | 0.88 | 0.55 | 0.69 | 0.83 | 0.71 | 0.67 | 0.55 | 0.91 |
| **GNINA Vina-type affinity** | 0.79 | - | 0.71 | 0.89 | 0.87 | 0.79 | 0.91 | 0.65 | 0.56 | 0.72 |
| **GenScore (mean of 4 models)** | 0.82 | 0.42 | - | 0.36 | 0.50 | 0.70 | 0.64 | 0.67 | 0.51 | 0.86 |
| **PIGNet2 ensemble** | 0.61 | 0.85 | 0.61 | - | 0.74 | 0.70 | 0.68 | 0.56 | 0.53 | 0.59 |
| **Uni-Dock Vina-type affinity** | 0.66 | 0.77 | 0.71 | 0.67 | - | 0.79 | 0.95 | 0.72 | 0.58 | 0.68 |
| **Uni-Dock + GenScore (mean of 4 models)** | 0.88 | 0.67 | 0.84 | 0.55 | 0.74 | - | 0.74 | 0.66 | 0.60 | 0.79 |
| **Vina (search pipeline)** | 0.75 | 0.85 | 0.72 | 0.72 | 0.95 | 0.81 | - | 0.74 | 0.62 | 0.70 |
| **BALM pKd (zero-shot)** | 0.56 | 0.70 | 0.59 | 0.63 | 0.58 | 0.62 | 0.61 | - | 0.41 | 0.62 |
| **Boltz-2 binder probability** | 0.59 | 0.60 | 0.57 | 0.61 | 0.58 | 0.50 | 0.56 | 0.51 | - | 0.52 |
| **heavy atoms** | 0.79 | 0.26 | 0.79 | 0.25 | 0.43 | 0.71 | 0.39 | 0.63 | 0.37 | - |

## Top-20 % overlap (share of a method's top fifth that another method also puts in its top fifth; chance 0.20)

| | GNINA CNN affinity | GNINA Vina-type affinity | GenScore (mean of 4 models) | PIGNet2 ensemble | Uni-Dock Vina-type affinity | Uni-Dock + GenScore (mean of 4 models) | Vina (search pipeline) | BALM pKd (zero-shot) | Boltz-2 binder probability | heavy atoms |
|---|---|---|---|---|---|---|---|---|---|---|
| **GNINA CNN affinity** | - | 0.30 | 0.57 | 0.30 | 0.30 | 0.57 | 0.50 | 0.30 | 0.30 | 0.67 |
| **GNINA Vina-type affinity** | 0.30 | - | 0.40 | 0.57 | 0.60 | 0.47 | 0.55 | 0.30 | 0.30 | 0.17 |
| **GenScore (mean of 4 models)** | 0.57 | 0.40 | - | 0.33 | 0.27 | 0.53 | 0.40 | 0.33 | 0.20 | 0.57 |
| **PIGNet2 ensemble** | 0.30 | 0.57 | 0.33 | - | 0.37 | 0.50 | 0.45 | 0.27 | 0.30 | 0.23 |
| **Uni-Dock Vina-type affinity** | 0.30 | 0.60 | 0.27 | 0.37 | - | 0.50 | 0.85 | 0.30 | 0.30 | 0.23 |
| **Uni-Dock + GenScore (mean of 4 models)** | 0.57 | 0.47 | 0.53 | 0.50 | 0.50 | - | 0.60 | 0.33 | 0.30 | 0.50 |
| **Vina (search pipeline)** | 0.50 | 0.55 | 0.40 | 0.45 | 0.85 | 0.60 | - | 0.30 | 0.29 | 0.35 |
| **BALM pKd (zero-shot)** | 0.30 | 0.30 | 0.33 | 0.27 | 0.30 | 0.33 | 0.30 | - | 0.20 | 0.30 |
| **Boltz-2 binder probability** | 0.30 | 0.30 | 0.20 | 0.30 | 0.30 | 0.30 | 0.29 | 0.20 | - | 0.10 |
| **heavy atoms** | 0.67 | 0.17 | 0.57 | 0.23 | 0.23 | 0.50 | 0.35 | 0.30 | 0.10 | - |

## Where the generator's molecules sit on each method's own scale

Medians of the 40 known binders and 40 decoys (same tools, same poses settings) and of the generator's molecules; the shares are of the generator's molecules scoring above the median decoy / above the median binder.

| method | median decoy | median binder | median generated | generated above median decoy | generated above median binder |
|---|---|---|---|---|---|
| GNINA CNN affinity | 7.59 | 8.32 | 6.74 | 0.12 | 0.01 |
| GNINA Vina-type affinity | 6.98 | 9.96 | 7.22 | 0.59 | 0.03 |
| GenScore (mean of 4 models) | 35.06 | 61.69 | 29.13 | 0.30 | 0.00 |
| PIGNet2 ensemble | 2.32 | 5.65 | 3.97 | 0.79 | 0.15 |
| Uni-Dock Vina-type affinity | 8.57 | 10.19 | 8.21 | 0.40 | 0.06 |
| Uni-Dock + GenScore (mean of 4 models) | 33.41 | 58.26 | 25.87 | 0.19 | 0.00 |
| Vina (search pipeline) | 9.61 | 10.30 | 8.02 | 0.18 | 0.09 |
| Boltz-2 binder probability | 0.10 | 0.54 | 0.10 | 0.50 | 0.00 |

Nearest-neighbour ECFP4 Tanimoto of the generator's molecules to the 140 known HER2 ligands of the benchmark (binders + weak): median 0.19, share above 0.4: 0.00.
