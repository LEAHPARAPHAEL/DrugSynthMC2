# External model `mlp` on the offline test

Criteria (held-out searches): {'spearman': 0.5, 'size_removed_spearman': 0.3, 'top_overlap': 0.4, 'beat_size_by': 0.1}; chance top overlap 0.1.

## genscore_mean (higher is better)

| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |
|---|---|---|---|---|---|---|---|
| size only | held-out searches | 869 | +0.69 | - | +0.23 | - | |
| size only | held-out playouts | 522 | +0.55 | - | +0.15 | - | |
| mlp seed 0 | held-out searches | 869 | +0.67 | +0.27 | +0.22 | 5.87 | FAIL size_removed_spearman, top_overlap, beat_size_by |
| mlp seed 0 | held-out playouts | 522 | +0.51 | +0.33 | +0.29 | 6.15 |  |
| mlp seed 1 | held-out searches | 869 | +0.66 | +0.30 | +0.24 | 6.13 | FAIL size_removed_spearman, top_overlap, beat_size_by |
| mlp seed 1 | held-out playouts | 522 | +0.50 | +0.34 | +0.21 | 6.30 |  |
| mlp seed 2 | held-out searches | 869 | +0.68 | +0.34 | +0.31 | 5.87 | FAIL top_overlap, beat_size_by |
| mlp seed 2 | held-out playouts | 522 | +0.50 | +0.31 | +0.25 | 6.63 |  |

## unidock_affinity (lower is better)

| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |
|---|---|---|---|---|---|---|---|
| size only | held-out searches | 869 | +0.53 | - | +0.12 | - | |
| size only | held-out playouts | 522 | +0.10 | - | +0.00 | - | |
| mlp seed 0 | held-out searches | 869 | +0.62 | +0.48 | +0.48 | 0.90 | FAIL beat_size_by |
| mlp seed 0 | held-out playouts | 522 | +0.56 | +0.56 | +0.29 | 1.45 |  |
| mlp seed 1 | held-out searches | 869 | +0.63 | +0.47 | +0.43 | 0.92 | PASS |
| mlp seed 1 | held-out playouts | 522 | +0.56 | +0.56 | +0.33 | 1.49 |  |
| mlp seed 2 | held-out searches | 869 | +0.58 | +0.46 | +0.40 | 0.95 | FAIL top_overlap, beat_size_by |
| mlp seed 2 | held-out playouts | 522 | +0.49 | +0.48 | +0.21 | 1.54 |  |

