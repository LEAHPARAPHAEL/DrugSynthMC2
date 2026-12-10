# Campaign report

Target column `genscore_mean` (higher = better). Prospective rho = Spearman between the model that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that falls below `random` means the searches are exploiting the model.

| round | kind | model | candidates | labelled | label failures | prospective rho (all) | prospective rho (random) | oracle mean: top | oracle mean: random | oracle best | trained | holdout rho | buffer | s generate | s label | s train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | bootstrap | - | 200 | 200 | 0 | - | - | - | - | 53.82 | 1 | 0.78 | 7157 | 2 | 242 | 333 |
| 1 | search | 1 | 875 | 250 | 0 | 0.20 | 0.05 | 40.86 | 37.65 | 60.54 | 2 | 0.78 | 7407 | 723 | 423 | 385 |
| 2 | search | 2 | 871 | 250 | 0 | 0.24 | 0.00 | 40.36 | 35.85 | 71.02 | 3 | 0.78 | 7657 | 723 | 345 | 418 |
| 3 | search | 3 | 865 | 250 | 0 | 0.10 | -0.07 | 40.21 | 39.86 | 57.00 | 4 | 0.78 | 7907 | 723 | 433 | 386 |
