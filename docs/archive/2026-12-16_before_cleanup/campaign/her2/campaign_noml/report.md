# Campaign report

Target column `genscore_mean` (higher = better). Prospective rho = Spearman between the model that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that falls below `random` means the searches are exploiting the model.

| round | kind | model | candidates | width | timeout | labelled | label failures | prospective rho (all) | prospective rho (random) | oracle mean: top | oracle mean: random | oracle best | oracle mean: all | oracle mean: results | trained | holdout rho | buffer | s generate | s label | s train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | search | - | 1006 | 8 | 1800 | 999 | 7 | - | - | - | - | 55.70 | 30.33 | 22.82 | - | - | 1006 | 729 | 613 | - |
