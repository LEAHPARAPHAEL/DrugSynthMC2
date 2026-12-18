# External model `chemberta` on the offline test

Criteria (held-out searches): {'spearman': 0.5, 'size_removed_spearman': 0.3, 'top_overlap': 0.4, 'beat_size_by': 0.1}; chance top overlap 0.1.

## genscore_mean (higher is better)

| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |
|---|---|---|---|---|---|---|---|
| size only | held-out searches | 869 | +0.69 | - | +0.23 | - | |
| size only | held-out playouts | 522 | +0.55 | - | +0.15 | - | |
| chemberta seed 0 | held-out searches | 869 | +0.70 | +0.33 | +0.19 | 5.70 | FAIL top_overlap, beat_size_by |
| chemberta seed 0 | held-out playouts | 522 | +0.56 | +0.39 | +0.23 | 5.82 |  |
| chemberta seed 1 | held-out searches | 869 | +0.69 | +0.29 | +0.20 | 5.64 | FAIL size_removed_spearman, top_overlap, beat_size_by |
| chemberta seed 1 | held-out playouts | 522 | +0.57 | +0.38 | +0.25 | 5.69 |  |
| chemberta seed 2 | held-out searches | 869 | +0.69 | +0.28 | +0.20 | 5.75 | FAIL size_removed_spearman, top_overlap, beat_size_by |
| chemberta seed 2 | held-out playouts | 522 | +0.57 | +0.38 | +0.19 | 5.69 |  |

## unidock_affinity (lower is better)

| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |
|---|---|---|---|---|---|---|---|
| size only | held-out searches | 869 | +0.53 | - | +0.12 | - | |
| size only | held-out playouts | 522 | +0.10 | - | +0.00 | - | |
| chemberta seed 0 | held-out searches | 869 | +0.68 | +0.53 | +0.40 | 0.88 | FAIL top_overlap |
| chemberta seed 0 | held-out playouts | 522 | +0.64 | +0.64 | +0.38 | 1.34 |  |
| chemberta seed 1 | held-out searches | 869 | +0.68 | +0.54 | +0.42 | 0.86 | PASS |
| chemberta seed 1 | held-out playouts | 522 | +0.64 | +0.65 | +0.40 | 1.34 |  |
| chemberta seed 2 | held-out searches | 869 | +0.67 | +0.53 | +0.36 | 0.88 | FAIL top_overlap |
| chemberta seed 2 | held-out playouts | 522 | +0.66 | +0.67 | +0.42 | 1.30 |  |

