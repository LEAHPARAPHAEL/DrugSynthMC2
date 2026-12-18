# Vina and Vinardo, as scored and after minimisation of the Uni-Dock pose

`so` = `--score_only` (pose as docked), `min` = `--minimize` (local relaxation under that function), `unidock` = the Uni-Dock energy. Formulas: min of the normalised components (G = GenScore 10..80, C = CNN affinity 5..9, Vina-type terms normalised with the 5th / 95th percentile of the HER2 prior playouts, the same range on every protein). Higher = better.

## 1. Binders vs decoys (80 molecules; 95 % interval about +-0.12): AUROC [size-removed]

| scorer | her2 | cdk6 | egfr | esr1 | parp1 | HER2 - CDK6 | HER2 - EGFR | HER2 - ESR1 | HER2 - PARP1 |
|---|---|---|---|---|---|---|---|---|---|
| raw unidock | 0.65 [0.70] | 0.66 [0.69] | 0.59 [0.62] | 0.30 [0.34] | 0.51 [0.51] | -0.01 | +0.06 | +0.35 | +0.14 |
| raw vina_so | 0.64 [0.70] | 0.64 [0.67] | 0.58 [0.61] | 0.30 [0.34] | 0.47 [0.46] | +0.01 | +0.06 | +0.35 | +0.18 |
| raw vina_min | 0.70 [0.72] | 0.66 [0.68] | 0.58 [0.59] | 0.33 [0.38] | 0.46 [0.46] | +0.04 | +0.12 | +0.37 | +0.24 |
| raw vinardo_so | 0.74 [0.73] | 0.71 [0.71] | 0.67 [0.68] | 0.37 [0.46] | 0.46 [0.46] | +0.04 | +0.07 | +0.37 | +0.28 |
| raw vinardo_min | 0.75 [0.74] | 0.76 [0.74] | 0.66 [0.66] | 0.42 [0.48] | 0.53 [0.50] | -0.01 | +0.10 | +0.33 | +0.23 |
| G,C (current) | 0.84 [0.82] | 0.61 [0.57] | 0.53 [0.53] | 0.56 [0.55] | 0.43 [0.42] | +0.22 | +0.31 | +0.27 | +0.40 |
| G,C,Vina-type (Uni-Dock energy; run B) | 0.83 [0.83] | 0.61 [0.57] | 0.53 [0.54] | 0.49 [0.59] | 0.43 [0.42] | +0.21 | +0.30 | +0.34 | +0.39 |
| G,C,Vinardo | 0.80 [0.80] | 0.61 [0.57] | 0.54 [0.54] | 0.50 [0.50] | 0.43 [0.42] | +0.19 | +0.27 | +0.30 | +0.37 |
| G,C,Vinardo after minimize | 0.81 [0.80] | 0.61 [0.57] | 0.53 [0.53] | 0.49 [0.59] | 0.43 [0.42] | +0.19 | +0.28 | +0.32 | +0.37 |
| G,C,Vina after minimize | 0.82 [0.82] | 0.61 [0.57] | 0.53 [0.53] | 0.49 [0.59] | 0.43 [0.42] | +0.21 | +0.29 | +0.33 | +0.39 |
| G,Cmin,Vinardo after minimize | 0.79 [0.79] | 0.62 [0.59] | 0.54 [0.54] | 0.49 [0.59] | 0.44 [0.43] | +0.18 | +0.25 | +0.30 | +0.35 |

## 2. How ligand-driven? Spearman of the same molecules' scores between HER2 and another protein

| set | scorer | HER2 vs CDK6 | HER2 vs EGFR | HER2 vs ESR1 | HER2 vs PARP1 | heavy atoms (HER2) |
|---|---|---|---|---|---|---|
| benchmark | raw unidock | 0.55 | 0.59 | 0.12 | 0.33 | -0.23 |
| benchmark | raw vina_so | 0.49 | 0.48 | 0.15 | 0.22 | -0.18 |
| benchmark | raw vina_min | 0.48 | 0.45 | 0.03 | 0.18 | -0.00 |
| benchmark | raw vinardo_so | 0.60 | 0.40 | 0.30 | 0.15 | -0.11 |
| benchmark | raw vinardo_min | 0.64 | 0.43 | 0.23 | 0.22 | 0.03 |
| benchmark | G,C (current) | 0.37 | 0.22 | 0.22 | 0.08 | 0.28 |
| benchmark | G,C,Vina-type (Uni-Dock energy; run B) | 0.37 | 0.26 | -0.01 | 0.07 | 0.19 |
| benchmark | G,C,Vinardo | 0.34 | 0.23 | nan | 0.06 | 0.15 |
| benchmark | G,C,Vinardo after minimize | 0.34 | 0.23 | -0.01 | 0.07 | 0.17 |
| benchmark | G,C,Vina after minimize | 0.37 | 0.24 | -0.02 | 0.08 | 0.22 |
| benchmark | G,Cmin,Vinardo after minimize | 0.21 | 0.21 | -0.01 | 0.01 | 0.18 |
| prior + loop | raw unidock | 0.87 | 0.78 | -0.33 | 0.72 | 0.58 |
| prior + loop | raw vina_so | 0.88 | 0.77 | -0.32 | 0.74 | 0.58 |
| prior + loop | raw vina_min | 0.88 | 0.77 | -0.32 | 0.74 | 0.60 |
| prior + loop | raw vinardo_so | 0.82 | 0.71 | -0.20 | 0.64 | 0.60 |
| prior + loop | raw vinardo_min | 0.82 | 0.71 | -0.20 | 0.71 | 0.63 |
| prior + loop | G,C (current) | 0.60 | 0.77 | 0.66 | 0.57 | 0.68 |
| prior + loop | G,C,Vina-type (Uni-Dock energy; run B) | 0.62 | 0.77 | -0.22 | 0.57 | 0.66 |
| prior + loop | G,C,Vinardo | 0.60 | 0.77 | 0.01 | 0.58 | 0.67 |
| prior + loop | G,C,Vinardo after minimize | 0.61 | 0.77 | 0.03 | 0.58 | 0.67 |
| prior + loop | G,C,Vina after minimize | 0.62 | 0.76 | -0.22 | 0.57 | 0.67 |
| prior + loop | G,Cmin,Vinardo after minimize | 0.63 | 0.77 | 0.01 | 0.57 | 0.68 |

## 3. What did the loop learn? Size-matched gain of the 40 loop molecules over the 40 prior playouts, in prior sd (the loop saw HER2 only)

| scorer | her2 | cdk6 | egfr | esr1 | parp1 |
|---|---|---|---|---|---|
| raw unidock | +1.02 | +0.53 | +0.36 | -0.45 | +0.17 |
| raw vina_so | +1.00 | +0.56 | +0.44 | -0.43 | +0.17 |
| raw vina_min | +0.92 | +0.51 | +0.41 | -0.40 | +0.14 |
| raw vinardo_so | +1.55 | +0.94 | +0.54 | +0.09 | +0.04 |
| raw vinardo_min | +1.24 | +0.84 | +0.52 | +0.13 | +0.05 |
| G,C (current) | +1.36 | +1.10 | +1.08 | +0.47 | +0.45 |
| G,C,Vina-type (Uni-Dock energy; run B) | +1.44 | +1.09 | +1.07 | -0.74 | +0.45 |
| G,C,Vinardo | +1.41 | +1.10 | +1.09 | -0.23 | +0.45 |
| G,C,Vinardo after minimize | +1.42 | +1.10 | +1.12 | -0.14 | +0.45 |
| G,C,Vina after minimize | +1.36 | +1.11 | +1.09 | -0.76 | +0.45 |
| G,Cmin,Vinardo after minimize | +1.36 | +1.47 | +0.91 | -0.14 | +0.77 |

## 4. What does the minimisation do?

| function | mean as docked | mean minimised | molecules worse than -3 as docked (kcal/mol) | after minimising |
|---|---|---|---|---|
| vina (HER2, 160 molecules) | -8.83 | -9.09 | 2 | 2 |
| vinardo (HER2, 160 molecules) | -7.30 | -8.05 | 6 | 6 |
