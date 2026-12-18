# Surrogates versus the real oracles on generator molecules

## Binding: BALM vs Vina, `her2` (n = 99, 1 docking failures dropped)

Spearman correlation, bootstrap 95 % interval; higher = BALM and Vina agree.

- BALM vs Vina: **+0.24 [+0.04, +0.42]**
- same, size removed (partial): **+0.09 [-0.12, +0.29]**
- baselines: Vina vs heavy atoms +0.30 [+0.08, +0.50]; BALM vs heavy atoms +0.51 [+0.33, +0.66]
- BALM vs Vina per heavy atom (ligand efficiency): -0.44 [-0.60, -0.26]
- top-20 % overlap: 0.30 of BALM's top fifth is in Vina's top fifth (random = 0.20)

| population | n | BALM vs Vina | partial (size removed) | Vina vs size |
|---|---|---|---|---|
| nmcs_l1 | 50 | +0.05 [-0.25, +0.32] | +0.04 [-0.29, +0.31] | +0.09 [-0.18, +0.33] |
| playout | 49 | +0.25 [-0.04, +0.50] | +0.03 [-0.25, +0.34] | +0.38 [+0.05, +0.68] |

| size tercile | n | heavy atoms | BALM vs Vina |
|---|---|---|---|
| small | 31 | 10-21 | +0.21 [-0.16, +0.53] |
| medium | 26 | 22-26 | -0.15 [-0.55, +0.23] |
| large | 42 | 27-49 | +0.18 [-0.13, +0.47] |
