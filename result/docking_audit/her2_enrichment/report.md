# HER2 (3PP0 receptor): can Vina separate known binders from decoys?

239 molecules docked (1 failures dropped): active 100, weak 40, decoy 99

AUROC for ranking the first group above the second (0.5 = chance). Last column: first-group molecules among the best-scored tenth.

| score | comparison | molecules | AUROC | top tenth |
|---|---|---|---|---|
| Vina (-affinity) | active vs decoy | 199 | 0.70 [+0.63, +0.78] | 16 of 19 |
| heavy atoms (control) | active vs decoy | 199 | 0.62 [+0.55, +0.71] | 18 of 19 |
| molecular weight (control) | active vs decoy | 199 | 0.57 [+0.49, +0.65] | 17 of 19 |
| logP (control) | active vs decoy | 199 | 0.55 [+0.48, +0.64] | 15 of 19 |
| Vina (-affinity) | active vs weak | 140 | 0.71 [+0.61, +0.80] | 12 of 14 |
| heavy atoms (control) | active vs weak | 140 | 0.83 [+0.75, +0.89] | 14 of 14 |
| molecular weight (control) | active vs weak | 140 | 0.82 [+0.73, +0.89] | 13 of 14 |
| logP (control) | active vs weak | 140 | 0.67 [+0.57, +0.76] | 11 of 14 |

Binders vs decoys at the same size (does Vina beat the size heuristic?):

| subset | molecules (binders) | Vina AUROC |
|---|---|---|
| small: 24-33 heavy atoms | 49 (20) | 0.56 [+0.40, +0.72] |
| medium: 34-36 heavy atoms | 66 (30) | 0.61 [+0.46, +0.74] |
| large: 37-59 heavy atoms | 84 (50) | 0.84 [+0.76, +0.92] |
| all, size removed by a linear fit | 199 (100) | 0.71 [+0.64, +0.78] |

Potency (actives + weak, n = 140): Spearman of -affinity with pChEMBL 0.44 [+0.28, +0.57]; with size removed 0.30 [+0.10, +0.45]; pChEMBL against size 0.45 [+0.29, +0.58]

Vina positive (no favourable pose) affinities: 0 of 239. Median -affinity (kcal/mol): active 10.43, weak 9.18, decoy 9.50.
