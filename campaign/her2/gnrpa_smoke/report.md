# Campaign report

Target column `genscore_mean` (higher = better). Prospective rho = Spearman between the model that selected a round's molecules and the oracle's labels of them (`random` = the unbiased slice). `gain vs prior` = the oracle target of the molecules of the round minus that of the prior's own playouts (round 0) of the same size: the number that must rise for the loop to work. A rising prospective rho and a rising `oracle mean: top` over the rounds mean the loop works; a `top` that falls below `random` means the searches are exploiting the model.

| round | kind | model | candidates | width | timeout | labelled | label failures | prospective rho (all) | prospective rho (random) | oracle mean: top | oracle mean: random | oracle best | oracle mean: all | oracle mean: results | gain vs prior (all) | gain vs prior (top) | gain vs prior (results) | trained | holdout rho | policy used | policy fitted | policy holdout gain | policy KL | buffer | s generate | s label | s train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | bootstrap | - | 250 | - | - | 247 | 3 | - | - | - | - | 57.25 | - | - | - | - | - | 1 | 0.82 | - | 1 | 33.795 | 0.150 | 250 | 10 | 227 | 1 |
| 1 | search | 1 | 120 | - | 300 | 50 | 0 | 0.16 | 0.82 | 35.08 | 35.06 | 56.09 | - | - | 4.43 | 4.68 | - | 2 | 0.88 | 1 | 2 | 32.590 | 0.150 | 300 | 9 | 58 | 1 |
| 2 | search | 2 | 119 | - | 300 | 50 | 0 | 0.31 | 0.59 | 33.45 | 30.04 | 47.52 | - | - | 2.75 | 2.79 | - | 3 | 0.80 | 2 | 3 | 31.031 | 0.150 | 350 | 9 | 43 | 1 |
| 3 | search | 3 | 120 | - | 300 | 50 | 0 | 0.40 | 0.77 | 38.66 | 34.67 | 75.02 | - | - | 5.65 | 7.97 | - | 4 | 0.83 | 3 | 4 | 24.847 | 0.150 | 400 | 9 | 52 | 1 |
