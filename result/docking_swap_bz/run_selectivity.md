# Run B and the GenScore-only run on HER2 and control proteins (Uni-Dock chain, Uni-Dock poses)

Gain = size-matched (3 heavy-atom bins) mean difference of the set over the prior playouts, in sd of the prior, per protein; contrast = z(HER2) - z(control) with z from the prior's mean and sd on each protein. Higher = better everywhere.

Heavy atoms (mean): prior 20.6, campaign_sample_gnrpa_bz_top 25.5, campaign_sample_gnrpa_bz_random 19.9, campaign_sample_gnrpa_vq_top 29.4, campaign_sample_gnrpa_vq_random 25.7.

## HER2 against PARP1

| scorer | set | gain HER2 | gain PARP1 | gain contrast | higher on HER2 (share) | Spearman HER2 vs PARP1 |
|---|---|---|---|---|---|---|
| vina-type energy | prior | +nan | +nan | +nan | 0.67 | 0.65 |
| vina-type energy | campaign_sample_gnrpa_bz_top | -0.07 | +0.40 | -0.54 | 0.41 | 0.56 |
| vina-type energy | campaign_sample_gnrpa_bz_random | +0.78 | +0.63 | +0.17 | 0.75 | 0.77 |
| vina-type energy | campaign_sample_gnrpa_vq_top | +1.63 | +0.87 | +0.87 | 0.61 | 0.34 |
| vina-type energy | campaign_sample_gnrpa_vq_random | +1.13 | +0.58 | +0.63 | 0.67 | 0.26 |
| CNN affinity | prior | +nan | +nan | +nan | 0.48 | 0.58 |
| CNN affinity | campaign_sample_gnrpa_bz_top | -0.12 | -0.14 | +0.02 | 0.59 | 0.38 |
| CNN affinity | campaign_sample_gnrpa_bz_random | +0.27 | +0.40 | -0.15 | 0.42 | 0.32 |
| CNN affinity | campaign_sample_gnrpa_vq_top | +0.27 | +0.21 | +0.06 | 0.69 | 0.26 |
| CNN affinity | campaign_sample_gnrpa_vq_random | +0.03 | -0.10 | +0.15 | 0.64 | 0.12 |
| GenScore | prior | +nan | +nan | +nan | 0.56 | 0.20 |
| GenScore | campaign_sample_gnrpa_bz_top | +0.11 | -0.15 | +0.21 | 0.73 | 0.23 |
| GenScore | campaign_sample_gnrpa_bz_random | +0.28 | +0.00 | +0.23 | 0.67 | -0.09 |
| GenScore | campaign_sample_gnrpa_vq_top | +0.59 | -0.14 | +0.60 | 0.88 | 0.04 |
| GenScore | campaign_sample_gnrpa_vq_random | +0.25 | -0.13 | +0.32 | 0.82 | -0.00 |
| consensus | prior | +nan | +nan | +nan | 0.36 | 0.46 |
| consensus | campaign_sample_gnrpa_bz_top | -0.09 | -0.12 | +0.03 | 0.55 | 0.36 |
| consensus | campaign_sample_gnrpa_bz_random | +0.17 | +0.04 | +0.12 | 0.38 | 0.26 |
| consensus | campaign_sample_gnrpa_vq_top | +0.61 | -0.01 | +0.59 | 0.82 | 0.13 |
| consensus | campaign_sample_gnrpa_vq_random | +0.23 | -0.28 | +0.48 | 0.78 | 0.15 |

## HER2 against CDK6

| scorer | set | gain HER2 | gain CDK6 | gain contrast | higher on HER2 (share) | Spearman HER2 vs CDK6 |
|---|---|---|---|---|---|---|
| vina-type energy | prior | +nan | +nan | +nan | 0.59 | 0.82 |
| vina-type energy | campaign_sample_gnrpa_bz_top | -0.07 | +0.40 | -0.76 | 0.40 | 0.78 |
| vina-type energy | campaign_sample_gnrpa_bz_random | +0.78 | +0.76 | +0.03 | 0.62 | 0.84 |
| vina-type energy | campaign_sample_gnrpa_vq_top | +1.63 | +1.44 | +0.31 | 0.46 | 0.42 |
| vina-type energy | campaign_sample_gnrpa_vq_random | +1.13 | +0.95 | +0.30 | 0.57 | 0.40 |
| CNN affinity | prior | +nan | +nan | +nan | 0.46 | 0.65 |
| CNN affinity | campaign_sample_gnrpa_bz_top | -0.12 | +0.03 | -0.18 | 0.46 | 0.12 |
| CNN affinity | campaign_sample_gnrpa_bz_random | +0.27 | +0.33 | -0.07 | 0.38 | 0.62 |
| CNN affinity | campaign_sample_gnrpa_vq_top | +0.27 | +0.51 | -0.29 | 0.47 | 0.21 |
| CNN affinity | campaign_sample_gnrpa_vq_random | +0.03 | +0.08 | -0.06 | 0.57 | 0.26 |
| GenScore | prior | +nan | +nan | +nan | 0.49 | 0.44 |
| GenScore | campaign_sample_gnrpa_bz_top | +0.11 | +0.05 | +0.05 | 0.53 | 0.06 |
| GenScore | campaign_sample_gnrpa_bz_random | +0.28 | +0.28 | -0.00 | 0.50 | 0.28 |
| GenScore | campaign_sample_gnrpa_vq_top | +0.59 | +0.35 | +0.22 | 0.75 | 0.06 |
| GenScore | campaign_sample_gnrpa_vq_random | +0.25 | -0.01 | +0.24 | 0.72 | 0.08 |
| consensus | prior | +nan | +nan | +nan | 0.35 | 0.61 |
| consensus | campaign_sample_gnrpa_bz_top | -0.09 | -0.01 | -0.07 | 0.47 | 0.05 |
| consensus | campaign_sample_gnrpa_bz_random | +0.17 | +0.08 | +0.09 | 0.40 | 0.55 |
| consensus | campaign_sample_gnrpa_vq_top | +0.61 | +0.52 | +0.10 | 0.62 | 0.16 |
| consensus | campaign_sample_gnrpa_vq_random | +0.23 | -0.01 | +0.25 | 0.66 | 0.14 |

## Consensus gain with 95 % bootstrap intervals (size-matched, prior sd)

| set | HER2 | PARP1 | CDK6 | HER2 - PARP1 | HER2 - CDK6 |
|---|---|---|---|---|---|
| campaign_sample_gnrpa_bz_top | -0.09 [-0.29, +0.11] | -0.12 [-0.38, +0.18] | -0.01 [-0.27, +0.34] | +0.03 [-0.20, +0.30] | -0.07 [-0.39, +0.26] |
| campaign_sample_gnrpa_bz_random | +0.17 [+0.02, +0.37] | +0.04 [-0.16, +0.35] | +0.08 [-0.14, +0.36] | +0.12 [-0.16, +0.33] | +0.09 [-0.15, +0.29] |
| campaign_sample_gnrpa_vq_top | +0.61 [+0.36, +0.86] | -0.01 [-0.30, +0.38] | +0.52 [+0.14, +0.91] | +0.59 [+0.28, +0.95] | +0.10 [-0.26, +0.44] |
| campaign_sample_gnrpa_vq_random | +0.23 [-0.01, +0.53] | -0.28 [-0.58, +0.07] | -0.01 [-0.30, +0.35] | +0.48 [+0.10, +0.90] | +0.25 [-0.19, +0.67] |

Raw consensus HER2 - PARP1, mean per set: prior +0.076, campaign_sample_gnrpa_bz_top +0.131, campaign_sample_gnrpa_bz_random +0.085, campaign_sample_gnrpa_vq_top +0.260, campaign_sample_gnrpa_vq_random +0.209

