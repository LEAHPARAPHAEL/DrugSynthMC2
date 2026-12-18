# External model `gnn` on the offline test

Criteria (held-out searches): {'spearman': 0.5, 'size_removed_spearman': 0.3, 'top_overlap': 0.4, 'beat_size_by': 0.1}; chance top overlap 0.1.

## genscore_mean (higher is better)

| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |
|---|---|---|---|---|---|---|---|
| size only | held-out searches | 869 | +0.69 | - | +0.23 | - | |
| size only | held-out playouts | 522 | +0.55 | - | +0.15 | - | |
| gnn seed 0 | held-out searches | 869 | +0.69 | +0.24 | +0.15 | 5.48 | FAIL size_removed_spearman, top_overlap, beat_size_by |
| gnn seed 0 | held-out playouts | 522 | +0.63 | +0.45 | +0.25 | 5.38 |  |
| gnn seed 1 | held-out searches | 869 | +0.69 | +0.27 | +0.19 | 5.48 | FAIL size_removed_spearman, top_overlap, beat_size_by |
| gnn seed 1 | held-out playouts | 522 | +0.63 | +0.46 | +0.21 | 5.44 |  |
| gnn seed 2 | held-out searches | 869 | +0.71 | +0.28 | +0.22 | 5.36 | FAIL size_removed_spearman, top_overlap, beat_size_by |
| gnn seed 2 | held-out playouts | 522 | +0.63 | +0.45 | +0.21 | 5.29 |  |

## unidock_affinity (lower is better)

| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |
|---|---|---|---|---|---|---|---|
| size only | held-out searches | 869 | +0.53 | - | +0.12 | - | |
| size only | held-out playouts | 522 | +0.10 | - | +0.00 | - | |
| gnn seed 0 | held-out searches | 869 | +0.72 | +0.58 | +0.42 | 0.84 | PASS |
| gnn seed 0 | held-out playouts | 522 | +0.72 | +0.72 | +0.50 | 1.27 |  |
| gnn seed 1 | held-out searches | 869 | +0.71 | +0.58 | +0.45 | 0.83 | PASS |
| gnn seed 1 | held-out playouts | 522 | +0.70 | +0.70 | +0.48 | 1.24 |  |
| gnn seed 2 | held-out searches | 869 | +0.72 | +0.59 | +0.44 | 0.82 | PASS |
| gnn seed 2 | held-out playouts | 522 | +0.71 | +0.71 | +0.50 | 1.21 |  |

