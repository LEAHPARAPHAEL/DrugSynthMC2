# Campaign report

Target column `genscore_mean` (higher = better). Prospective rho = Spearman between the model that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that falls below `random` means the searches are exploiting the model.

| round | kind | model | candidates | width | timeout | labelled | label failures | prospective rho (all) | prospective rho (random) | oracle mean: top | oracle mean: random | oracle best | trained | holdout rho | buffer | s generate | s label | s train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | bootstrap | - | 200 | - | - | 200 | 0 | - | - | - | - | 53.82 | 1 | 0.78 | 7157 | 2 | 242 | 333 |
| 1 | search | 1 | 875 | - | - | 250 | 0 | 0.20 | 0.05 | 40.86 | 37.65 | 60.54 | 2 | 0.78 | 7407 | 723 | 423 | 385 |
| 2 | search | 2 | 871 | - | - | 250 | 0 | 0.24 | 0.00 | 40.36 | 35.85 | 71.02 | 3 | 0.78 | 7657 | 723 | 345 | 418 |
| 3 | search | 3 | 865 | - | - | 250 | 0 | 0.10 | -0.07 | 40.21 | 39.86 | 57.00 | 4 | 0.78 | 7907 | 723 | 433 | 386 |
| 4 | search | 4 | 876 | 0 | 200 | 250 | 0 | 0.28 | 0.41 | 42.10 | 38.96 | 71.20 | 5 | 0.79 | 8157 | 1203 | 401 | 446 |
| 5 | search | 5 | 864 | 0 | 200 | 250 | 0 | 0.03 | 0.12 | 37.35 | 38.29 | 55.28 | 6 | 0.78 | 8407 | 1202 | 376 | 391 |
