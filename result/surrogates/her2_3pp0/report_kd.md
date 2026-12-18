# Surrogates versus the real oracles on generator molecules

## Binding: BALM vs Vina, `her2` (n = 99, 1 docking failures dropped)

Spearman correlation, bootstrap 95 % interval; higher = BALM and Vina agree.

- BALM vs Vina: **+0.22 [+0.02, +0.41]**
- same, size removed (partial): **+0.07 [-0.13, +0.27]**
- baselines: Vina vs heavy atoms +0.30 [+0.08, +0.50]; BALM vs heavy atoms +0.56 [+0.38, +0.70]
- BALM vs Vina per heavy atom (ligand efficiency): -0.49 [-0.64, -0.31]
- top-20 % overlap: 0.25 of BALM's top fifth is in Vina's top fifth (random = 0.20)

| population | n | BALM vs Vina | partial (size removed) | Vina vs size |
|---|---|---|---|---|
| nmcs_l1 | 50 | -0.01 [-0.27, +0.23] | -0.06 [-0.34, +0.21] | +0.09 [-0.18, +0.33] |
| playout | 49 | +0.27 [-0.03, +0.52] | +0.09 [-0.22, +0.37] | +0.38 [+0.05, +0.68] |

| size tercile | n | heavy atoms | BALM vs Vina |
|---|---|---|---|
| small | 31 | 10-21 | +0.19 [-0.21, +0.52] |
| medium | 26 | 22-26 | -0.13 [-0.52, +0.27] |
| large | 42 | 27-49 | +0.11 [-0.18, +0.39] |
