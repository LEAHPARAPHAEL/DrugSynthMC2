# Campaign report

Target column `genscore_mean` (higher = better). Prospective rho = Spearman between the model that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that falls below `random` means the searches are exploiting the model.

| round | kind | model | candidates | width | timeout | labelled | label failures | prospective rho (all) | prospective rho (random) | oracle mean: top | oracle mean: random | oracle best | trained | holdout rho | buffer | s generate | s label | s train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | bootstrap | - | 1000 | - | - | 994 | 6 | - | - | - | - | 57.08 | 1 | 0.83 | 1000 | 37 | 617 | 46 |
| 1 | search | 1 | 960 | 8 | 900 | 250 | 0 | 0.06 | -0.06 | 42.88 | 40.83 | 69.20 | 2 | 0.89 | 1250 | 4363 | 473 | 71 |
| 2 | search | 2 | 960 | 8 | 1800 | 250 | 0 | 0.08 | 0.30 | 41.18 | 40.38 | 62.75 | 3 | 0.90 | 1500 | 4184 | 477 | 71 |
| 3 | search | 3 | 960 | 8 | 1800 | 250 | 0 | -0.03 | 0.08 | 41.35 | 42.36 | 56.94 | 4 | 0.90 | 1750 | 4768 | 480 | 95 |
| 4 | search | 4 | 960 | 8 | 1800 | 250 | 0 | 0.14 | -0.01 | 40.62 | 40.62 | 55.68 | 5 | 0.89 | 2000 | 4056 | 475 | 115 |
| 5 | search | 5 | 960 | 8 | 1800 | 250 | 0 | 0.08 | -0.13 | 43.22 | 42.64 | 62.63 | 6 | 0.87 | 2250 | 3936 | 482 | 140 |
