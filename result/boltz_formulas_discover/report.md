# Formula discovery against Boltz-2 (nested, held-out molecules only)

409 labelled molecules (329 generated). Folds: 4 x 5 scaffold-cluster folds (mean over all folds), and leave-one-source-out (one fold per run / selection group). Spearman on the GENERATED held-out molecules; `partial` = heavy atoms regressed out; `top20_y` = mean Boltz-2 probability of the held-out top 20 % by the method (generated molecules overall: 0.205).


## scaffold-cluster

| method | Spearman | sd over folds | size removed | top 20 % Boltz-2 |
|---|---|---|---|---|
| DISCOVERED (nested) | 0.419 | 0.100 | 0.448 | 0.305 |
| hand: strict SA gate x Vina-type | 0.455 | 0.065 | 0.477 | 0.279 |
| config vq: min(G,C,V) x strict SA x QED^0.5 | 0.407 | 0.091 | 0.411 | 0.312 |
| GenScore alone | 0.221 | 0.100 | 0.292 | 0.248 |
| -SA alone | 0.397 | 0.087 | 0.398 | 0.260 |
| -Vina-type alone | 0.405 | 0.070 | 0.449 | 0.263 |
| ridge on oracle + descriptors | 0.368 | 0.093 | 0.395 | 0.284 |
| forest on the molecule alone (desc + SA + QED + ECFP4) | 0.579 | 0.094 | 0.594 | 0.319 |
| monotone boosting (oracle columns + SA + QED, signs fixed) | 0.414 | 0.084 | 0.436 | 0.276 |

## leave-one-source-out

| method | Spearman | sd over folds | size removed | top 20 % Boltz-2 |
|---|---|---|---|---|
| DISCOVERED (nested) | 0.297 | 0.299 | 0.301 | 0.276 |
| hand: strict SA gate x Vina-type | 0.397 | 0.258 | 0.373 | 0.267 |
| config vq: min(G,C,V) x strict SA x QED^0.5 | 0.332 | 0.282 | 0.234 | 0.264 |
| GenScore alone | -0.078 | 0.300 | 0.025 | 0.198 |
| -SA alone | 0.395 | 0.265 | 0.231 | 0.274 |
| -Vina-type alone | 0.279 | 0.176 | 0.339 | 0.240 |
| ridge on oracle + descriptors | 0.110 | 0.343 | 0.141 | 0.260 |
| forest on the molecule alone (desc + SA + QED + ECFP4) | 0.419 | 0.295 | 0.404 | 0.271 |
| monotone boosting (oracle columns + SA + QED, signs fixed) | 0.223 | 0.320 | 0.238 | 0.243 |

## Formula fitted on all labels (in-sample numbers are optimistic)

`[unidock_affinity falls from -8.65 (0) to -10.4 (1)]^0.5 x [genscore_mean rises from 38.3 (0) to 50.2 (1)]^0.5 x [sa falls from 3.04 (0) to 2.12 (1)]^0.5 x [n_s falls from 3 (0) to 0 (1)]`

in-sample Spearman (generated) 0.481, size removed 0.512, benchmark AUROC 0.816; fitness trace [0.388, 0.453, 0.508, 0.527]


## Terms chosen in the scaffold-cluster folds (how stable is the formula?)

- sa: in 20 of 20 fits
- unidock_affinity: in 18 of 20 fits
- genscore_mean: in 16 of 20 fits
- n_s: in 12 of 20 fits
- fsp3: in 3 of 20 fits
- rings: in 2 of 20 fits
- heavy_atoms: in 2 of 20 fits
- n_nh: in 2 of 20 fits
- tpsa: in 1 of 20 fits
- unidock_cnn_score: in 1 of 20 fits
- logp: in 1 of 20 fits
