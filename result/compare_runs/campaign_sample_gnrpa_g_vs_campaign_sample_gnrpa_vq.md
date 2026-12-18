# campaign_sample_gnrpa_g against campaign_sample_gnrpa_vq: raw oracle columns of the two buffers

Last 5 search rounds against the run's own round-0 bootstrap (random playouts). Gain = size-matched (3 heavy-atom bins) mean difference in sd of the bootstrap; higher = better for every column (the Uni-Dock energy is flipped). `random` = the unbiased slice of each round (150 molecules), `all` = every labelled molecule of those rounds (top, uncertain, random slices).

## 1. Gain over the bootstrap on each raw column

| run | molecules | slice | GenScore | CNN affinity | Vina-type energy (flipped) | SA (lower = better) | QED | heavy atoms |
|---|---|---|---|---|---|---|---|---|
| campaign_sample_gnrpa_g | 749 | random | +0.36 | +0.18 | +1.20 | 2.08 (bootstrap 2.90) | 0.59 (0.59) | 23.6 (20.9) |
| campaign_sample_gnrpa_g | 3499 | all | +0.59 | +0.36 | +1.40 | 2.22 (bootstrap 2.90) | 0.48 (0.59) | 27.5 (20.9) |
| campaign_sample_gnrpa_g | 2250 | top | +0.71 | +0.34 | +1.78 | 2.28 (bootstrap 2.90) | 0.44 (0.59) | 28.9 (20.9) |
| campaign_sample_gnrpa_vq | 750 | random | +0.45 | +0.28 | +1.25 | 2.22 (bootstrap 2.90) | 0.55 (0.59) | 25.3 (20.9) |
| campaign_sample_gnrpa_vq | 3500 | all | +0.63 | +0.44 | +1.42 | 2.32 (bootstrap 2.90) | 0.46 (0.59) | 28.1 (20.9) |
| campaign_sample_gnrpa_vq | 2250 | top | +0.71 | +0.42 | +1.79 | 2.36 (bootstrap 2.90) | 0.42 (0.59) | 29.6 (20.9) |

## 2. Chemistry of the last rounds (each cell: `random` slice / `top` slice)

| run | nitrile share | ester share | rings (mean) | heavy atoms (mean) | SA (mean) |
|---|---|---|---|---|---|
| campaign_sample_gnrpa_g | 0.009 / 0.006 | 0.144 / 0.152 | 3.12 / 3.91 | 23.6 / 28.9 | 2.08 / 2.28 |
| campaign_sample_gnrpa_vq | 0.009 / 0.010 | 0.080 / 0.061 | 3.50 / 4.22 | 25.3 / 29.6 | 2.22 / 2.36 |

## 3. Do the scorers that were not optimised follow? (last rounds, `random` slice, Spearman)

| run | GenScore vs CNN | GenScore vs Vina-type | CNN vs Vina-type | GenScore vs heavy atoms | CNN vs heavy atoms |
|---|---|---|---|---|---|
| campaign_sample_gnrpa_g | 0.57 | 0.34 | 0.36 | 0.36 | 0.34 |
| campaign_sample_gnrpa_vq | 0.62 | 0.29 | 0.24 | 0.20 | 0.18 |

## 4. The best molecules by GenScore of the last rounds (top 100 of all labelled): do the other columns agree?

| run | GenScore | CNN affinity | Vina-type energy | SA | heavy atoms | nitrile share | ester share |
|---|---|---|---|---|---|---|---|
| campaign_sample_gnrpa_g | 50.8 | 7.40 | -11.01 | 2.45 | 30.4 | 0.01 | 0.14 |
| campaign_sample_gnrpa_vq | 51.8 | 7.58 | -11.10 | 2.49 | 30.5 | 0.02 | 0.05 |

## 5. Progress per round: mean of the `random` slice (GenScore | CNN affinity | heavy atoms)

| round | campaign_sample_gnrpa_g | campaign_sample_gnrpa_vq |
|---|---|---|
| 1 | 28.2 | 6.01 | 24.7 | 29.0 | 6.21 | 25.1 |
| 2 | 28.8 | 6.05 | 24.7 | 28.9 | 6.20 | 24.2 |
| 3 | 28.9 | 6.07 | 24.4 | 30.2 | 6.36 | 24.7 |
| 4 | 28.7 | 6.03 | 24.6 | 29.6 | 6.32 | 24.1 |
| 5 | 29.5 | 6.15 | 24.1 | 29.2 | 6.24 | 24.0 |
| 6 | 29.8 | 6.14 | 23.9 | 29.1 | 6.20 | 24.5 |
| 7 | 29.3 | 6.03 | 23.5 | 30.2 | 6.25 | 24.0 |
| 8 | 30.3 | 6.10 | 23.8 | 29.7 | 6.25 | 24.4 |
| 9 | 29.6 | 6.01 | 23.7 | 30.4 | 6.25 | 24.4 |
| 10 | 29.0 | 5.96 | 23.0 | 30.5 | 6.36 | 24.8 |
| 11 | 29.3 | 6.09 | 23.5 | 31.3 | 6.38 | 25.6 |
| 12 | 29.8 | 6.13 | 23.6 | 30.0 | 6.27 | 25.2 |
| 13 | 29.8 | 6.18 | 23.8 | 31.1 | 6.29 | 25.7 |
| 14 | 29.0 | 6.00 | 23.3 | 29.9 | 6.24 | 25.1 |
| 15 | 29.3 | 6.03 | 23.9 | 31.1 | 6.26 | 25.0 |

Molecules in both buffers: 1037 (of 10995 and 10994).

