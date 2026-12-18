# HER2 (3PP0 kinase domain): can Boltz-2 separate known binders from decoys?

80 molecules with a Boltz-2 prediction (40 binders, 40 decoys); 79 of them also docked with Vina.

AUROC for ranking binders above decoys (0.5 = chance), 95 % bootstrap interval.

| score | molecules | AUROC |
|---|---|---|
| Boltz-2 binder probability | 80 | 0.96 [+0.90, +1.00] |
| Boltz-2 predicted pIC50 | 80 | 0.91 [+0.84, +0.97] |
| heavy atoms (control) | 80 | 0.61 [+0.47, +0.73] |
| molecular weight (control) | 80 | 0.56 [+0.41, +0.68] |
| logP (control) | 80 | 0.56 [+0.43, +0.68] |

The same molecules scored by Vina:

| score | molecules | AUROC |
|---|---|---|
| Vina (-affinity), same molecules | 79 | 0.65 [+0.53, +0.77] |
| Boltz-2 binder probability, same molecules | 79 | 0.97 [+0.91, +1.00] |
| Boltz-2 predicted pIC50, same molecules | 79 | 0.91 [+0.83, +0.97] |

Size removed (residual of a linear fit on heavy atoms):

| score | molecules | AUROC |
|---|---|---|
| Boltz-2 binder probability | 80 | 0.95 [+0.89, +1.00] |
| Boltz-2 predicted pIC50 | 80 | 0.89 [+0.81, +0.95] |

Pearson correlation of the binder probability with heavy atoms: 0.12. Median probability: binders 0.54, decoys 0.10.
