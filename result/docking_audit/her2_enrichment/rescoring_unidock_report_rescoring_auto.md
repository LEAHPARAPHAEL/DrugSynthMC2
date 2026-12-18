# HER2 (3PP0): Uni-Dock + GenScore on the binder / decoy benchmark

40 ChEMBL HER2 binders and 40 property-matched kinase decoys (the 80 molecules of the Boltz-2 and GNINA runs). Uni-Dock 1.1.0 (CUDA), Vina scoring function, the search's Vina box, receptor `her2_3pp0.pdbqt`, 9 modes requested, seed 0, one batch call for all molecules. AUROC binders over decoys (0.5 = chance), 95 % bootstrap interval.

| score | n | AUROC | AUROC, size removed | correlation with heavy atoms |
|---|---|---|---|---|
| Uni-Dock fast: Vina-type affinity, top pose | 80 | 0.68 [+0.57, +0.80] | 0.72 [+0.60, +0.83] | -0.40 |
| Uni-Dock fast + GenScore GT_0.0_1, top pose | 80 | 0.78 [+0.68, +0.88] | 0.75 [+0.65, +0.86] | +0.14 |
| Uni-Dock fast + GenScore GT_ft_0.5_1, top pose | 80 | 0.75 [+0.64, +0.85] | 0.72 [+0.61, +0.83] | +0.14 |
| Uni-Dock fast + GenScore GT_ft_1.0_1, top pose | 80 | 0.77 [+0.66, +0.87] | 0.75 [+0.64, +0.86] | +0.17 |
| Uni-Dock fast + GenScore GatedGCN_ft_0.5_1, top pose | 80 | 0.77 [+0.67, +0.87] | 0.76 [+0.65, +0.86] | +0.13 |
| Uni-Dock fast + GenScore mean of 4, top pose | 80 | 0.76 [+0.65, +0.86] | 0.75 [+0.64, +0.85] | +0.15 |
| Uni-Dock fast + GenScore mean of 4, best pose | 80 | 0.81 [+0.71, +0.90] | 0.78 [+0.67, +0.89] | +0.16 |
| Uni-Dock balance: Vina-type affinity, top pose | 80 | 0.71 [+0.59, +0.82] | 0.74 [+0.63, +0.85] | -0.38 |
| Uni-Dock balance + GenScore GT_0.0_1, top pose | 80 | 0.84 [+0.75, +0.93] | 0.82 [+0.72, +0.91] | +0.15 |
| Uni-Dock balance + GenScore GT_ft_0.5_1, top pose | 80 | 0.83 [+0.73, +0.92] | 0.81 [+0.71, +0.90] | +0.15 |
| Uni-Dock balance + GenScore GT_ft_1.0_1, top pose | 80 | 0.85 [+0.75, +0.93] | 0.82 [+0.72, +0.91] | +0.19 |
| Uni-Dock balance + GenScore GatedGCN_ft_0.5_1, top pose | 80 | 0.87 [+0.78, +0.94] | 0.85 [+0.76, +0.93] | +0.16 |
| Uni-Dock balance + GenScore mean of 4, top pose | 80 | 0.85 [+0.76, +0.93] | 0.82 [+0.73, +0.91] | +0.16 |
| Uni-Dock balance + GenScore mean of 4, best pose | 80 | 0.86 [+0.76, +0.94] | 0.83 [+0.72, +0.92] | +0.20 |
| Uni-Dock detail: Vina-type affinity, top pose | 80 | 0.69 [+0.56, +0.79] | 0.73 [+0.62, +0.84] | -0.41 |
| Uni-Dock detail + GenScore GT_0.0_1, top pose | 80 | 0.82 [+0.73, +0.90] | 0.80 [+0.70, +0.89] | +0.20 |
| Uni-Dock detail + GenScore GT_ft_0.5_1, top pose | 80 | 0.80 [+0.70, +0.89] | 0.78 [+0.67, +0.88] | +0.21 |
| Uni-Dock detail + GenScore GT_ft_1.0_1, top pose | 80 | 0.82 [+0.72, +0.91] | 0.81 [+0.70, +0.90] | +0.24 |
| Uni-Dock detail + GenScore GatedGCN_ft_0.5_1, top pose | 80 | 0.85 [+0.76, +0.93] | 0.83 [+0.73, +0.92] | +0.21 |
| Uni-Dock detail + GenScore mean of 4, top pose | 80 | 0.82 [+0.72, +0.91] | 0.81 [+0.71, +0.90] | +0.22 |
| Uni-Dock detail + GenScore mean of 4, best pose | 80 | 0.84 [+0.74, +0.92] | 0.81 [+0.70, +0.91] | +0.19 |
| [GNINA rescoring_auto] CNN affinity, top pose | 80 | 0.86 [+0.77, +0.93] | 0.83 [+0.74, +0.91] | +0.47 |
| [GNINA rescoring_auto] Vina-type affinity, top pose | 80 | 0.77 [+0.67, +0.87] | 0.79 [+0.68, +0.88] | -0.17 |
| [GNINA rescoring_auto poses] + GenScore mean of 4, top pose | 80 | 0.85 [+0.76, +0.94] | 0.83 [+0.73, +0.93] | +0.10 |
| [Boltz-2] binder probability | 80 | 0.96 [+0.90, +1.00] | 0.95 [+0.89, +0.99] | +0.12 |
| [CPU Vina of the search] -affinity | 79 | 0.65 [+0.52, +0.76] | 0.68 [+0.55, +0.78] | -0.21 |
| [control] heavy atoms | 80 | 0.61 [+0.49, +0.74] | 0.50 [+0.50, +0.50] | +1.00 |

## Time per molecule (seconds, RTX 4060 + 12 cores, whole batch of 80 divided by 80)

| mode | ligand preparation (obabel) | docking (GPU) | pose conversion | GenScore, 4 models | poses per molecule |
|---|---|---|---|---|---|
| fast | 0.020 | 0.207 | 0.002 | 4.06 | 6.2 |
| balance | 0.021 | 0.423 | 0.002 | 4.09 | 6.3 |
| detail | 0.020 | 0.510 | 0.002 | 4.05 | 6.2 |

Other tools on the same machine (earlier runs): GNINA docking 17 s per molecule, CPU Vina about 57 s, Boltz-2 70-90 s.
