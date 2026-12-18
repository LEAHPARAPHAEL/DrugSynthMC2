# Boltz-2 ablations

24 molecules (generated, <= 32 heavy atoms, spread over the labelled probability range).


## Reduced settings (reference: `default`)

| condition | n | Spearman with ref | Pearson | mean abs diff | mean prob | s / molecule |
|---|---|---|---|---|---|---|
| aff1_rec1_s50 | 24 | 0.97 | 0.99 | 0.015 | 0.225 | 143 |

## Protein ablation, against the real HER2 run (alignment, `aff1_rec1_s50` settings) (reference: `aff1_rec1_s50`)

| condition | n | Spearman with ref | Pearson | mean abs diff | mean prob | s / molecule |
|---|---|---|---|---|---|---|
| aff1_rec1_s50@cdk6_noMSA | 24 | 0.85 | 0.83 | 0.062 | 0.200 | 37 |
| aff1_rec1_s50@esr1_lbd_noMSA | 24 | 0.71 | 0.55 | 0.106 | 0.256 | 32 |
| aff1_rec1_s50@her2_noMSA | 24 | 0.93 | 0.95 | 0.039 | 0.243 | 32 |
| aff1_rec1_s50@her2_pocketAla | 24 | 0.51 | 0.44 | 0.184 | 0.363 | 35 |

## Protein ablation, against the HER2 run without alignment (reference: `aff1_rec1_s50@her2_noMSA`)

| condition | n | Spearman with ref | Pearson | mean abs diff | mean prob | s / molecule |
|---|---|---|---|---|---|---|
| aff1_rec1_s50@cdk6_noMSA | 24 | 0.87 | 0.79 | 0.077 | 0.200 | 37 |
| aff1_rec1_s50@esr1_lbd_noMSA | 24 | 0.71 | 0.60 | 0.091 | 0.256 | 32 |
| aff1_rec1_s50@her2_pocketAla | 24 | 0.57 | 0.46 | 0.172 | 0.363 | 35 |
