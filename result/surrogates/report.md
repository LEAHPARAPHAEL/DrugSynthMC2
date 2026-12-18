# Surrogates versus the real oracles on generator molecules

## Binding: BALM vs Vina, `ar` (n = 78, 2 docking failures dropped)

Spearman correlation, bootstrap 95 % interval; higher = BALM and Vina agree.

- BALM vs Vina: **-0.45 [-0.63, -0.25]**
- same, size removed (partial): **-0.25 [-0.47, +0.00]**
- baselines: Vina vs heavy atoms -0.84 [-0.90, -0.77]; BALM vs heavy atoms +0.41 [+0.19, +0.61]
- BALM vs Vina per heavy atom (ligand efficiency): -0.49 [-0.67, -0.28]
- top-20 % overlap: 0.19 of BALM's top fifth is in Vina's top fifth (random = 0.20)

| population | n | BALM vs Vina | partial (size removed) | Vina vs size |
|---|---|---|---|---|
| nmcs_l1 | 40 | -0.33 [-0.60, -0.00] | -0.17 [-0.51, +0.17] | -0.84 [-0.94, -0.67] |
| playout | 38 | -0.54 [-0.76, -0.22] | -0.27 [-0.60, +0.11] | -0.84 [-0.91, -0.69] |

| size tercile | n | heavy atoms | BALM vs Vina |
|---|---|---|---|
| small | 24 | 10-21 | -0.10 [-0.44, +0.30] |
| medium | 21 | 22-26 | -0.33 [-0.72, +0.16] |
| large | 33 | 27-41 | -0.46 [-0.73, -0.08] |

## Synthesizability: DeepSA vs AiZynthFinder (n = 599, 117 solved, unsolved rate 80.5%)

AUROC of each score for predicting 'AiZynthFinder found no route' (0.5 = chance, 1 = perfect).

- **DeepSA p(hard): 0.74 [+0.70, +0.79]**
- RDKit SA score: 0.94 [+0.92, +0.96]
- heavy atoms: 0.82 [+0.79, +0.86]
- ring count: 0.72 [+0.67, +0.76]

Mean DeepSA p(hard): solved 0.08, unsolved 0.32.

| population | n | unsolved rate | DeepSA AUROC | SA score AUROC |
|---|---|---|---|---|
| nmcs_l1 | 300 | 84.7% | 0.60 [+0.52, +0.68] | 0.92 [+0.88, +0.95] |
| playout | 299 | 76.3% | 0.84 [+0.79, +0.88] | 0.96 [+0.94, +0.98] |

| size tercile | n | heavy atoms | unsolved rate | DeepSA AUROC | SA score AUROC |
|---|---|---|---|---|---|
| small | 192 | 10-19 | 58.3% | 0.78 [+0.72, +0.84] | 0.91 [+0.87, +0.95] |
| medium | 205 | 20-26 | 83.4% | 0.62 [+0.52, +0.71] | 0.93 [+0.88, +0.96] |
| large | 202 | 27-53 | 98.5% | 0.95 [+0.88, +1.00] | 0.92 [+0.76, +1.00] |

Confusion at DeepSA's 0.5 threshold:

| | AiZynthFinder solved | AiZynthFinder unsolved |
|---|---|---|
| DeepSA easy | 112 | 339 |
| DeepSA hard | 5 | 143 |
