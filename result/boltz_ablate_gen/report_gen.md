# Boltz-2: HER2 against PARP1 (reduced settings, no alignment, seed 0)

Binder probability (0..1). contrast = P(HER2) - P(control). binders / decoys = the 80-molecule benchmark, prior / loop = 40 prior playouts and 40 molecules of the loop's last rounds (the docking swap's subset).

## 1. Mean probability per set

| set | n | HER2 | control | contrast | share higher on HER2 | Spearman HER2 vs control |
|---|---|---|---|---|---|---|
| binders | 40 | 0.637 | 0.488 | +0.149 | 0.80 | 0.11 |
| decoys | 40 | 0.149 | 0.542 | -0.393 | 0.00 | 0.41 |
| prior | 40 | 0.146 | 0.415 | -0.269 | 0.03 | 0.55 |
| loop | 40 | 0.206 | 0.588 | -0.382 | 0.00 | 0.28 |

## 2. Benchmark: do the binders stand out, and does the contrast help? (AUROC, 95 % bootstrap interval)

| score | AUROC | interval |
|---|---|---|
| her2 | 0.96 | [0.90, 1.00] |
| control | 0.46 | [0.32, 0.58] |
| contrast | 0.97 | [0.91, 1.00] |

## 3. Generated molecules: what the loop gained in Boltz-2 probability (size-matched: loop - prior in 3 heavy-atom bins; bootstrap interval over molecules)

| quantity | loop - prior | 95 % interval |
|---|---|---|
| her2 | +0.035 | [-0.028, +0.112] |
| control | +0.053 | [-0.024, +0.144] |
| contrast | -0.017 | [-0.093, +0.081] |

Heavy atoms (mean): binders 36.8, decoys 34.7, prior 18.8, loop 24.1.

