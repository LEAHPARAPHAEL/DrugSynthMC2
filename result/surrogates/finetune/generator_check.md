# Models trained on ChEMBL AR ligands, applied to the generator's molecules

Nearest-neighbour Tanimoto (ECFP4) to the 2333 training ligands: generator molecules median 0.23 (share above 0.4: 1%); held-out ChEMBL ligands of other scaffolds median 0.58 (share above 0.4: 84%).

| model | predicted pKd (mean, sd) | Spearman with heavy atoms |
|---|---|---|
| rf_ecfp | 6.07, 0.39 | -0.07 |
| chemberta | 5.93, 0.78 | +0.11 |
| balm_ft | 5.89, 0.69 | +0.08 |
| rf_ecfp+decoys | 4.33, 0.49 | +0.38 |
| chemberta+decoys | 4.50, 0.70 | +0.30 |
| balm_ft+decoys | 4.44, 0.70 | +0.15 |

Agreement between models on the generator molecules (Spearman):

| | rf_ecfp | chemberta | balm_ft | rf_ecfp+decoys | chemberta+decoys | balm_ft+decoys |
|---|---|---|---|---|---|---|
| rf_ecfp | +1.00 | +0.29 | +0.30 | +0.16 | +0.01 | +0.06 |
| chemberta | +0.29 | +1.00 | +0.36 | +0.14 | +0.30 | +0.16 |
| balm_ft | +0.30 | +0.36 | +1.00 | +0.14 | +0.10 | +0.25 |
| rf_ecfp+decoys | +0.16 | +0.14 | +0.14 | +1.00 | +0.36 | +0.30 |
| chemberta+decoys | +0.01 | +0.30 | +0.10 | +0.36 | +1.00 | +0.59 |
| balm_ft+decoys | +0.06 | +0.16 | +0.25 | +0.30 | +0.59 | +1.00 |

For reference only (Vina is not the truth), Spearman with -Vina affinity on the 78 docked molecules: rf_ecfp +0.20, chemberta +0.02, balm_ft +0.08, rf_ecfp+decoys -0.17, chemberta+decoys -0.23, balm_ft+decoys -0.08