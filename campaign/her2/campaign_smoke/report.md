# Campaign report

Target column `genscore_mean` (higher = better). Prospective rho = Spearman between the model that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that falls below `random` means the searches are exploiting the model.

| round | kind | model | candidates | labelled | label failures | prospective rho (all) | prospective rho (random) | oracle mean: top | oracle mean: random | oracle best | trained | holdout rho | buffer | s generate | s label | s train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | bootstrap | - | 150 | 150 | 0 | - | - | - | - | 47.15 | 1 | 0.68 | 150 | 1 | 109 | 1 |
| 1 | search | 1 | 93 | 20 | 0 | -0.00 | 0.70 | 36.68 | 37.29 | 41.74 | 2 | 0.72 | 170 | 361 | 88 | 1 |
| 2 | search | 2 | 87 | 20 | 0 | 0.32 | 0.60 | 34.96 | 34.81 | 40.69 | 3 | 0.48 | 190 | 361 | 95 | 0 |
