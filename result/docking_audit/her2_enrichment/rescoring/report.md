# HER2 (3PP0): binders vs decoys with GNINA, GenScore and PIGNet2

40 binders (ChEMBL HER2, pChEMBL >= 7) and 40 property-matched kinase decoys; poses from GNINA (box = the Vina box + 10 A, exhaustiveness 8, 9 poses) into 3PP0. AUROC of ranking binders above decoys (0.5 = chance), 95 % bootstrap interval; 'size removed' = residual after a linear fit on heavy atoms.

| score | n | AUROC | AUROC, size removed | correlation with heavy atoms |
|---|---|---|---|---|
| GNINA Vina-type affinity (-minimizedAffinity), top pose | 80 | 0.74 [+0.63, +0.84] | 0.73 [+0.61, +0.83] | +0.12 |
| GNINA Vina-type affinity (-minimizedAffinity), best pose | 80 | 0.73 [+0.61, +0.83] | 0.72 [+0.59, +0.83] | +0.12 |
| GNINA CNN pose score, top pose | 80 | 0.69 [+0.57, +0.81] | 0.74 [+0.62, +0.85] | -0.34 |
| GNINA CNN pose score, best pose | 80 | 0.69 [+0.57, +0.81] | 0.74 [+0.62, +0.85] | -0.34 |
| GNINA CNN affinity (pKd), top pose | 80 | 0.82 [+0.73, +0.91] | 0.79 [+0.69, +0.88] | +0.26 |
| GNINA CNN affinity (pKd), best pose | 80 | 0.85 [+0.76, +0.93] | 0.81 [+0.72, +0.90] | +0.26 |
| GNINA CNN score x affinity (CNN_VS-like), top pose | 80 | 0.73 [+0.62, +0.84] | 0.77 [+0.66, +0.86] | -0.19 |
| GenScore GT_0.0_1, top pose | 80 | 0.88 [+0.81, +0.95] | 0.86 [+0.78, +0.94] | +0.06 |
| GenScore GT_0.0_1, best pose | 80 | 0.92 [+0.85, +0.98] | 0.91 [+0.84, +0.97] | +0.11 |
| GenScore GT_0.5_1, top pose | 80 | 0.87 [+0.79, +0.94] | 0.83 [+0.73, +0.92] | +0.16 |
| GenScore GT_0.5_1, best pose | 80 | 0.89 [+0.80, +0.96] | 0.85 [+0.75, +0.93] | +0.20 |
| GenScore GT_ft_0.5_1, top pose | 80 | 0.85 [+0.77, +0.93] | 0.83 [+0.74, +0.92] | +0.09 |
| GenScore GT_ft_0.5_1, best pose | 80 | 0.89 [+0.81, +0.96] | 0.87 [+0.78, +0.94] | +0.15 |
| GenScore GT_ft_1.0_1, top pose | 80 | 0.86 [+0.78, +0.94] | 0.84 [+0.75, +0.92] | +0.12 |
| GenScore GT_ft_1.0_1, best pose | 80 | 0.92 [+0.84, +0.98] | 0.89 [+0.81, +0.96] | +0.20 |
| GenScore GatedGCN_0.5_1, top pose | 80 | 0.85 [+0.76, +0.93] | 0.82 [+0.72, +0.91] | +0.17 |
| GenScore GatedGCN_0.5_1, best pose | 80 | 0.88 [+0.79, +0.95] | 0.84 [+0.75, +0.93] | +0.21 |
| GenScore GatedGCN_ft_0.5_1, top pose | 80 | 0.85 [+0.77, +0.93] | 0.82 [+0.74, +0.91] | +0.12 |
| GenScore GatedGCN_ft_0.5_1, best pose | 80 | 0.86 [+0.77, +0.94] | 0.83 [+0.73, +0.91] | +0.14 |
| GenScore GatedGCN_ft_1.0_1, top pose | 80 | 0.84 [+0.74, +0.92] | 0.81 [+0.71, +0.90] | +0.13 |
| GenScore GatedGCN_ft_1.0_1, best pose | 80 | 0.85 [+0.76, +0.93] | 0.81 [+0.71, +0.90] | +0.16 |
| PIGNet2 ensemble (-energy), top pose | 80 | 0.74 [+0.64, +0.83] | 0.71 [+0.60, +0.80] | +0.31 |
| PIGNet2 ensemble (-energy), best pose | 80 | 0.69 [+0.57, +0.80] | 0.67 [+0.55, +0.78] | +0.43 |
| PIGNet2 single model pda_0 (-energy), top pose | 80 | 0.77 [+0.65, +0.86] | 0.74 [+0.62, +0.84] | +0.38 |
| Boltz-2 binder probability | 80 | 0.96 [+0.90, +1.00] | 0.95 [+0.89, +0.99] | +0.12 |
| Boltz-2 predicted pIC50 | 80 | 0.91 [+0.83, +0.97] | 0.89 [+0.81, +0.95] | +0.36 |
| Vina (the search's docking, -affinity) | 79 | 0.65 [+0.52, +0.76] | 0.68 [+0.55, +0.78] | -0.21 |
| heavy atoms (control) | 80 | 0.61 [+0.49, +0.74] | 0.50 [+0.50, +0.50] | +1.00 |

## Execution time per molecule (seconds; mean, median)

| step | mean | median | molecules |
|---|---|---|---|
| GNINA docking + CNN rescoring (this machine, 4060 + 12 cores) | 16.88 | 16.15 | 80 |
| GenScore GT_0.0_1 (9 poses, graph building included) | 1.09 | 1.06 | 79 |
| GenScore GT_0.5_1 (9 poses, graph building included) | 1.09 | 1.09 | 79 |
| GenScore GT_ft_0.5_1 (9 poses, graph building included) | 1.09 | 1.11 | 79 |
| GenScore GT_ft_1.0_1 (9 poses, graph building included) | 1.07 | 1.09 | 79 |
| GenScore GatedGCN_0.5_1 (9 poses, graph building included) | 0.96 | 0.96 | 79 |
| GenScore GatedGCN_ft_0.5_1 (9 poses, graph building included) | 0.95 | 0.95 | 79 |
| GenScore GatedGCN_ft_1.0_1 (9 poses, graph building included) | 0.96 | 0.96 | 79 |
| PIGNet2 4-model ensemble (9 poses: protonation, PyMOL pocket, graph, 4 nets) | 0.31 | 0.31 | 79 |
| Boltz-2 (structure + affinity, same GPU; measured 2026-12-08/09) | about 70-90 | | 80 |
| Vina CPU, exhaustiveness 32 (the search's docking; measured 2026-12-08) | about 57 | | |
