# Classical scoring functions on Uni-Dock poses

First Uni-Dock pose of every ligand, rescored without search by GNINA's `vina`, `vinardo`, `ad4_scoring` and `dkoes_scoring` (no CNN); `unidock` = the Uni-Dock energy itself. Sign flipped, higher = better.

## 1. Binders vs decoys (80 molecules): AUROC [size-removed] (potency among binders)

| protein | unidock | vina | vinardo | ad4_scoring | dkoes_scoring |
|---|---|---|---|---|---|
| her2 | 0.67 [0.72] (+0.35) | 0.66 [0.72] (+0.30) | 0.78 [0.77] (+0.34) | 0.66 [0.67] (+0.18) | 0.55 [0.49] (+0.17) |
| cdk6 | 0.68 [0.71] (+0.47) | 0.66 [0.69] (+0.46) | 0.71 [0.73] (+0.32) | 0.66 [0.64] (+0.52) | 0.53 [0.46] (+0.41) |
| egfr | 0.64 [0.64] (+0.39) | 0.61 [0.60] (+0.23) | 0.73 [0.72] (+0.21) | 0.64 [0.58] (+0.18) | 0.41 [0.35] (+0.08) |

## 2. How ligand-driven is each function? Spearman of the same molecules' scores between proteins, and with heavy atoms

| set | function | HER2 vs CDK6 | HER2 vs EGFR | CDK6 vs EGFR | heavy atoms (HER2) |
|---|---|---|---|---|---|
| benchmark | unidock | 0.62 | 0.54 | 0.69 | -0.21 |
| benchmark | vina | 0.53 | 0.39 | 0.61 | -0.20 |
| benchmark | vinardo | 0.62 | 0.46 | 0.44 | -0.08 |
| benchmark | ad4_scoring | 0.49 | 0.38 | 0.53 | 0.24 |
| benchmark | dkoes_scoring | 0.45 | 0.47 | 0.57 | 0.42 |
| prior + loop | unidock | 0.86 | 0.79 | 0.87 | 0.56 |
| prior + loop | vina | 0.87 | 0.79 | 0.85 | 0.57 |
| prior + loop | vinardo | 0.79 | 0.74 | 0.71 | 0.56 |
| prior + loop | ad4_scoring | 0.79 | 0.78 | 0.77 | 0.77 |
| prior + loop | dkoes_scoring | 0.85 | 0.82 | 0.79 | 0.77 |
