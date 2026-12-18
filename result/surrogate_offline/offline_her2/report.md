# Offline test of the surrogate

6959 labelled molecules (2498 playouts, 4461 from 250 searches); training 5568, held-out searches 869, held-out playouts 522.
Criteria on the held-out SEARCH molecules (fixed before looking): {'spearman': 0.5, 'size_removed_spearman': 0.3, 'top_overlap': 0.4, 'beat_size_by': 0.1}. Chance level of the top overlap: 0.1.
The size baseline predicts with heavy-atom count alone. Test-retest of the oracle itself (GPU docking): Spearman about 0.90.

## genscore_mean (higher is better)

| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |
|---|---|---|---|---|---|---|---|
| size only | held-out searches | 869 | +0.69 | - | +0.23 | - | |
| size only | held-out playouts | 522 | +0.55 | - | +0.15 | - | |
| rf | held-out searches | 869 | +0.68 | +0.19 | +0.17 | 5.70 | FAIL size_removed_spearman, top_overlap, beat_size_by |
| rf | held-out playouts | 522 | +0.58 | +0.37 | +0.13 | 5.99 |  |
| mlp | held-out searches | 869 | +0.69 | +0.30 | +0.27 | 5.69 | FAIL top_overlap, beat_size_by |
| mlp | held-out playouts | 522 | +0.56 | +0.36 | +0.25 | 6.01 |  |

Learning curve (Spearman on the held-out searches, by number of training molecules):

- rf: 250: +0.67, 500: +0.67, 1000: +0.69, 2000: +0.68, 5568: +0.69
- mlp: 250: +0.56, 500: +0.58, 1000: +0.62, 2000: +0.66, 5568: +0.70

## unidock_affinity (lower is better)

| model | test set | n | Spearman | size removed | top overlap | RMSE | verdict |
|---|---|---|---|---|---|---|---|
| size only | held-out searches | 869 | +0.53 | - | +0.12 | - | |
| size only | held-out playouts | 522 | +0.10 | - | +0.00 | - | |
| rf | held-out searches | 869 | +0.59 | +0.34 | +0.20 | 0.91 | FAIL top_overlap, beat_size_by |
| rf | held-out playouts | 522 | +0.58 | +0.57 | +0.38 | 1.37 |  |
| mlp | held-out searches | 869 | +0.59 | +0.42 | +0.35 | 0.91 | FAIL top_overlap, beat_size_by |
| mlp | held-out playouts | 522 | +0.58 | +0.57 | +0.31 | 1.37 |  |

Learning curve (Spearman on the held-out searches, by number of training molecules):

- rf: 250: +0.59, 500: +0.57, 1000: +0.58, 2000: +0.57, 5568: +0.58
- mlp: 250: +0.59, 500: +0.56, 1000: +0.55, 2000: +0.57, 5568: +0.60

