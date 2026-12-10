# Campaign report

Target column `genscore_mean` (higher = better). Prospective rho = Spearman between the model that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that falls below `random` means the searches are exploiting the model.

| round | kind | model | candidates | labelled | label failures | prospective rho (all) | prospective rho (random) | oracle mean: top | oracle mean: random | oracle best | trained | holdout rho | buffer | s generate | s label | s train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | bootstrap | - | 150 | 150 | 0 | - | - | - | - | 46.37 | 1 | 0.69 | 150 | 1 | 215 | 2 |
| 1 | search | 1 | 87 | 20 | 0 | -0.10 | -0.10 | 34.88 | 37.02 | 42.59 | 2 | 0.78 | 170 | 361 | 54 | 0 |
| 2 | search | 2 | 90 | 20 | 0 | 0.19 | -0.60 | 34.70 | 36.10 | 42.60 | 3 | 0.74 | 190 | 361 | 48 | 0 |
