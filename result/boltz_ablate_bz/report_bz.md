# Boltz-2: the Boltz-labelled run's molecules on HER2 and on PARP1

HER2 = the run's own label (reduced setting, no alignment); PARP1 = this check, same setting. contrast = P(HER2) - P(PARP1).

| set | n | P(HER2) | P(PARP1) | contrast | share higher on HER2 | Spearman HER2 vs PARP1 | heavy atoms |
|---|---|---|---|---|---|---|---|
| prior | 30 | 0.141 | 0.413 | -0.271 | 0.03 | 0.31 | 20.9 |
| top | 35 | 0.385 | 0.647 | -0.262 | 0.00 | 0.17 | 27.2 |
| polynitro | 25 | 0.519 | 0.668 | -0.148 | 0.12 | 0.39 | 24.3 |

By number of nitro groups (all molecules of the check):

| nitro groups | n | P(HER2) | P(PARP1) |
|---|---|---|---|
| 0 | 42 | 0.220 | 0.493 |
| 1-2 | 23 | 0.369 | 0.623 |
| 3-4 | 20 | 0.488 | 0.655 |
| 5 or more | 5 | 0.646 | 0.717 |

Spearman of P(PARP1) with the number of nitro groups 0.46, of P(HER2) 0.68; with heavy atoms PARP1 0.44, HER2 0.17.

