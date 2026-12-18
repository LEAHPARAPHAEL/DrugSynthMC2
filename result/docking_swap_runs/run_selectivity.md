# Run B and the GenScore-only run on HER2 and control proteins (Uni-Dock chain, Uni-Dock poses)

Gain = size-matched (3 heavy-atom bins) mean difference of the set over the prior playouts, in sd of the prior, per protein; contrast = z(HER2) - z(control) with z from the prior's mean and sd on each protein. Higher = better everywhere.

Heavy atoms (mean): prior 20.7, campaign_sample_gnrpa_g_top 29.2, campaign_sample_gnrpa_g_random 23.6, campaign_sample_gnrpa_vq_top 29.7, campaign_sample_gnrpa_vq_random 25.3.

## HER2 against PARP1

| scorer | set | gain HER2 | gain PARP1 | gain contrast | higher on HER2 (share) | Spearman HER2 vs PARP1 |
|---|---|---|---|---|---|---|
| vina-type energy | prior | +nan | +nan | +nan | 0.70 | 0.59 |
| vina-type energy | campaign_sample_gnrpa_g_top | +1.78 | +0.79 | +1.00 | 0.68 | 0.42 |
| vina-type energy | campaign_sample_gnrpa_g_random | +1.41 | +1.10 | +0.31 | 0.82 | 0.49 |
| vina-type energy | campaign_sample_gnrpa_vq_top | +1.86 | +0.88 | +0.99 | 0.59 | 0.06 |
| vina-type energy | campaign_sample_gnrpa_vq_random | +1.32 | +0.96 | +0.37 | 0.75 | 0.30 |
| CNN affinity | prior | +nan | +nan | +nan | 0.47 | 0.61 |
| CNN affinity | campaign_sample_gnrpa_g_top | +0.27 | +0.09 | +0.19 | 0.72 | 0.24 |
| CNN affinity | campaign_sample_gnrpa_g_random | +0.79 | +0.40 | +0.43 | 0.72 | 0.15 |
| CNN affinity | campaign_sample_gnrpa_vq_top | +0.34 | +0.06 | +0.30 | 0.70 | 0.00 |
| CNN affinity | campaign_sample_gnrpa_vq_random | +0.43 | +0.15 | +0.30 | 0.71 | 0.20 |
| GenScore | prior | +nan | +nan | +nan | 0.50 | 0.09 |
| GenScore | campaign_sample_gnrpa_g_top | +0.68 | -0.25 | +0.70 | 0.91 | -0.02 |
| GenScore | campaign_sample_gnrpa_g_random | +0.88 | +0.08 | +0.61 | 0.86 | -0.02 |
| GenScore | campaign_sample_gnrpa_vq_top | +0.55 | -0.36 | +0.69 | 0.89 | 0.03 |
| GenScore | campaign_sample_gnrpa_vq_random | +0.58 | -0.11 | +0.52 | 0.83 | 0.11 |
| consensus | prior | +nan | +nan | +nan | 0.32 | 0.42 |
| consensus | campaign_sample_gnrpa_g_top | +0.68 | -0.05 | +0.65 | 0.82 | 0.05 |
| consensus | campaign_sample_gnrpa_g_random | +0.85 | +0.12 | +0.65 | 0.82 | 0.07 |
| consensus | campaign_sample_gnrpa_vq_top | +0.61 | -0.18 | +0.70 | 0.85 | 0.03 |
| consensus | campaign_sample_gnrpa_vq_random | +0.54 | +0.06 | +0.43 | 0.79 | 0.13 |

## HER2 against CDK6

| scorer | set | gain HER2 | gain CDK6 | gain contrast | higher on HER2 (share) | Spearman HER2 vs CDK6 |
|---|---|---|---|---|---|---|
| vina-type energy | prior | +nan | +nan | +nan | 0.62 | 0.76 |
| vina-type energy | campaign_sample_gnrpa_g_top | +1.78 | +1.34 | +0.60 | 0.49 | 0.49 |
| vina-type energy | campaign_sample_gnrpa_g_random | +1.41 | +1.35 | +0.07 | 0.62 | 0.55 |
| vina-type energy | campaign_sample_gnrpa_vq_top | +1.86 | +1.44 | +0.56 | 0.51 | 0.29 |
| vina-type energy | campaign_sample_gnrpa_vq_random | +1.32 | +1.22 | +0.13 | 0.58 | 0.42 |
| CNN affinity | prior | +nan | +nan | +nan | 0.49 | 0.66 |
| CNN affinity | campaign_sample_gnrpa_g_top | +0.27 | +0.25 | +0.03 | 0.61 | 0.26 |
| CNN affinity | campaign_sample_gnrpa_g_random | +0.79 | +0.59 | +0.24 | 0.54 | 0.33 |
| CNN affinity | campaign_sample_gnrpa_vq_top | +0.34 | +0.21 | +0.15 | 0.72 | 0.18 |
| CNN affinity | campaign_sample_gnrpa_vq_random | +0.43 | +0.26 | +0.20 | 0.68 | 0.25 |
| GenScore | prior | +nan | +nan | +nan | 0.52 | 0.43 |
| GenScore | campaign_sample_gnrpa_g_top | +0.68 | -0.03 | +0.64 | 0.82 | -0.12 |
| GenScore | campaign_sample_gnrpa_g_random | +0.88 | +0.28 | +0.55 | 0.69 | 0.09 |
| GenScore | campaign_sample_gnrpa_vq_top | +0.55 | +0.02 | +0.48 | 0.80 | 0.03 |
| GenScore | campaign_sample_gnrpa_vq_random | +0.58 | +0.12 | +0.41 | 0.78 | 0.09 |
| consensus | prior | +nan | +nan | +nan | 0.33 | 0.58 |
| consensus | campaign_sample_gnrpa_g_top | +0.68 | +0.05 | +0.62 | 0.78 | 0.08 |
| consensus | campaign_sample_gnrpa_g_random | +0.85 | +0.29 | +0.56 | 0.67 | 0.21 |
| consensus | campaign_sample_gnrpa_vq_top | +0.61 | +0.10 | +0.51 | 0.77 | 0.08 |
| consensus | campaign_sample_gnrpa_vq_random | +0.54 | +0.11 | +0.43 | 0.73 | 0.13 |

## Consensus gain with 95 % bootstrap intervals (size-matched, prior sd)

| set | HER2 | PARP1 | CDK6 | HER2 - PARP1 | HER2 - CDK6 |
|---|---|---|---|---|---|
| campaign_sample_gnrpa_g_top | +0.68 [+0.41, +1.03] | -0.05 [-0.43, +0.31] | +0.05 [-0.27, +0.49] | +0.65 [+0.24, +1.04] | +0.62 [+0.16, +0.98] |
| campaign_sample_gnrpa_g_random | +0.85 [+0.63, +1.15] | +0.12 [-0.11, +0.42] | +0.29 [+0.05, +0.73] | +0.65 [+0.37, +0.92] | +0.56 [+0.30, +0.82] |
| campaign_sample_gnrpa_vq_top | +0.61 [+0.31, +0.95] | -0.18 [-0.52, +0.14] | +0.10 [-0.21, +0.50] | +0.70 [+0.29, +1.08] | +0.51 [+0.07, +0.94] |
| campaign_sample_gnrpa_vq_random | +0.54 [+0.28, +0.95] | +0.06 [-0.26, +0.44] | +0.11 [-0.17, +0.51] | +0.43 [+0.08, +0.81] | +0.43 [+0.04, +0.83] |

Raw consensus HER2 - PARP1, mean per set: prior +0.066, campaign_sample_gnrpa_g_top +0.260, campaign_sample_gnrpa_g_random +0.191, campaign_sample_gnrpa_vq_top +0.262, campaign_sample_gnrpa_vq_random +0.192

