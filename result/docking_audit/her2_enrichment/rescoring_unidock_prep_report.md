# Ligand preparation: RDKit (benchmark) against the search's scrub pipeline

80 molecules (40 ChEMBL HER2 binders, 40 matched decoys), Uni-Dock `balance`, seed 0, receptor 3PP0, first pose. AUROC binders over decoys with a 95 % bootstrap interval; difference = this variant minus the baseline on the same resampled molecules; rho = Spearman correlation of the per-molecule scores with the baseline's.

## Uni-Dock Vina-type affinity, top pose

| preparation | n | AUROC | difference to baseline | rho with baseline |
|---|---|---|---|---|
| baseline (RDKit, conformer seed 0, Uni-Dock seed 0: the benchmark's) | 80 | 0.71 [+0.59, +0.82] | - | - |
| rdkit_seed1 | 80 | 0.67 [+0.55, +0.78] | -0.04 [-0.09, +0.00] | +0.94 |
| rdkit_seed2 | 80 | 0.70 [+0.58, +0.81] | -0.01 [-0.09, +0.06] | +0.81 |
| rdkit_seed3 | 80 | 0.67 [+0.55, +0.79] | -0.04 [-0.10, +0.02] | +0.91 |
| rdkit0_dock1 | 80 | 0.68 [+0.56, +0.79] | -0.03 [-0.08, +0.02] | +0.93 |
| rdkit_flat | 80 | 0.69 [+0.57, +0.80] | -0.02 [-0.11, +0.07] | +0.74 |
| scrub | 80 | 0.60 [+0.46, +0.72] | -0.11 [-0.22, -0.02] | +0.74 |
| scrub_dock1 | 80 | 0.60 [+0.47, +0.72] | -0.11 [-0.21, -0.02] | +0.72 |
| scrub_dock2 | 80 | 0.61 [+0.48, +0.73] | -0.10 [-0.19, -0.02] | +0.78 |
| scrub_flat | 80 | 0.62 [+0.48, +0.73] | -0.10 [-0.19, -0.01] | +0.76 |

Repeats of one preparation (AUROC per run; the spread is the noise of the pipeline):

- RDKit, identical input ligands (conformer seed 0; seed 1 gives the same conformers), repeated runs: 0.71, 0.67, 0.68 (mean 0.69, sd 0.02, range 0.67-0.71)
- RDKit, different conformers (seeds 0, 2, 3): 0.71, 0.70, 0.67 (mean 0.69, sd 0.02, range 0.67-0.71)
- scrub + obabel (search pipeline), same ligands, Uni-Dock seeds 0-2: 0.60, 0.60, 0.61 (mean 0.60, sd 0.01, range 0.60-0.61)

- scrub, molecules with protonation changed (n = 32): mean score shift -0.13 (sd 2.03), rho with baseline +0.71
- scrub, molecules with unchanged (n = 48): mean score shift +0.36 (sd 1.35), rho with baseline +0.76
- scrub_flat, molecules with protonation changed (n = 32): mean score shift +0.01 (sd 1.79), rho with baseline +0.75
- scrub_flat, molecules with unchanged (n = 48): mean score shift -0.14 (sd 2.02), rho with baseline +0.76

## Uni-Dock + GenScore mean of 4, top pose

| preparation | n | AUROC | difference to baseline | rho with baseline |
|---|---|---|---|---|
| baseline (RDKit, conformer seed 0, Uni-Dock seed 0: the benchmark's) | 80 | 0.85 [+0.76, +0.93] | - | - |
| rdkit_seed1 | 80 | 0.78 [+0.67, +0.88] | -0.07 [-0.14, -0.00] | +0.85 |
| rdkit_seed2 | 80 | 0.75 [+0.62, +0.85] | -0.10 [-0.20, -0.01] | +0.68 |
| rdkit_seed3 | 80 | 0.77 [+0.66, +0.87] | -0.08 [-0.16, -0.00] | +0.77 |
| rdkit0_dock1 | 80 | 0.79 [+0.68, +0.88] | -0.06 [-0.12, -0.00] | +0.87 |
| rdkit_flat | 80 | 0.75 [+0.63, +0.86] | -0.10 [-0.21, +0.00] | +0.58 |
| scrub | 80 | 0.73 [+0.60, +0.83] | -0.12 [-0.22, -0.04] | +0.65 |
| scrub_dock1 | 80 | 0.70 [+0.57, +0.82] | -0.15 [-0.25, -0.06] | +0.69 |
| scrub_dock2 | 80 | 0.73 [+0.60, +0.84] | -0.12 [-0.21, -0.05] | +0.75 |
| scrub_flat | 80 | 0.72 [+0.60, +0.83] | -0.13 [-0.23, -0.04] | +0.65 |

Repeats of one preparation (AUROC per run; the spread is the noise of the pipeline):

- RDKit, identical input ligands (conformer seed 0; seed 1 gives the same conformers), repeated runs: 0.85, 0.78, 0.79 (mean 0.81, sd 0.04, range 0.78-0.85)
- RDKit, different conformers (seeds 0, 2, 3): 0.85, 0.75, 0.77 (mean 0.79, sd 0.05, range 0.75-0.85)
- scrub + obabel (search pipeline), same ligands, Uni-Dock seeds 0-2: 0.73, 0.70, 0.73 (mean 0.72, sd 0.01, range 0.70-0.73)

- scrub, molecules with protonation changed (n = 32): mean score shift -0.80 (sd 11.21), rho with baseline +0.73
- scrub, molecules with unchanged (n = 48): mean score shift -1.38 (sd 13.17), rho with baseline +0.61
- scrub_flat, molecules with protonation changed (n = 32): mean score shift +0.25 (sd 12.49), rho with baseline +0.64
- scrub_flat, molecules with unchanged (n = 48): mean score shift -3.67 (sd 14.60), rho with baseline +0.62

