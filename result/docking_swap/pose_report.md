# Pose generators in the protein swap

Pose sources: `unidock` (campaign), `gnina` (docking, exhaustiveness 8), `vina` (CPU, exhaustiveness 16). Scorers: Vina-type energy of the generator (sign flipped), GNINA CNN affinity (native for gnina poses, rescoring for the others), GenScore mean, consensus = min of the normalised GenScore and CNN. Higher = better everywhere.

## 1. Binders vs decoys, AUROC (80 molecules; 95 % bootstrap interval about +-0.12) and potency among the binders

| poses | protein | vina_type AUROC (potency) | cnn AUROC (potency) | genscore AUROC (potency) | consensus AUROC (potency) |
|---|---|---|---|---|---|
| unidock | her2 | 0.66 (+0.33) | 0.80 (+0.46) | 0.85 (+0.30) | 0.84 (+0.31) |
| unidock | cdk6 | 0.67 (+0.42) | 0.70 (+0.09) | 0.57 (+0.08) | 0.61 (+0.09) |
| unidock | egfr | 0.66 (+0.22) | 0.62 (+0.03) | 0.49 (-0.07) | 0.53 (-0.08) |
| unidock | akt1 | 0.57 (+0.33) | 0.51 (-0.19) | 0.46 (+0.11) | 0.49 (-0.18) |
| unidock | esr1 | 0.29 (-0.21) | 0.69 (+0.11) | 0.33 (+0.24) | 0.56 (+0.28) |
| unidock | parp1 | 0.52 (+0.32) | 0.53 (+0.14) | 0.42 (+0.11) | 0.43 (+0.14) |
| gnina | her2 | 0.80 (+0.46) | 0.88 (+0.45) | 0.87 (+0.28) | 0.87 (+0.30) |
| gnina | cdk6 | 0.62 (+0.24) | 0.85 (+0.16) | 0.79 (+0.14) | 0.79 (+0.14) |
| gnina | parp1 | 0.57 (+0.25) | 0.68 (+0.15) | 0.69 (+0.24) | 0.69 (+0.24) |
| vina | her2 | 0.73 (+0.39) | 0.78 (+0.41) | 0.83 (+0.37) | 0.82 (+0.30) |
| vina | cdk6 | 0.68 (+0.39) | 0.74 (+0.36) | 0.55 (+0.25) | 0.63 (+0.35) |
| vina | parp1 | 0.53 (+0.26) | 0.53 (+0.03) | 0.50 (+0.26) | 0.51 (+0.16) |

## 2. What did the loop learn, by pose generator? (the 40 prior playouts and 40 loop molecules of every engine, same molecules everywhere)

Size-matched mean difference loop - prior (3 heavy-atom bins), in standard deviations of the prior, per protein. The loop saw HER2 only; Uni-Dock was its pose generator.

| poses | scorer | her2 | cdk6 | egfr |
|---|---|---|---|---|
| unidock | vina_type | +0.98 | +0.50 | +0.36 |
| unidock | cnn | +1.05 | +0.56 | +0.65 |
| unidock | genscore | +0.97 | +1.02 | +0.74 |
| unidock | consensus | +1.36 | +1.10 | +1.08 |
| gnina | vina_type | +1.66 | +0.48 | n/a |
| gnina | cnn | +0.39 | +0.46 | n/a |
| gnina | genscore | +1.15 | +1.34 | n/a |
| gnina | consensus | +0.96 | +1.17 | n/a |
| vina | vina_type | +0.92 | +0.36 | n/a |
| vina | cnn | +1.07 | +0.65 | n/a |
| vina | genscore | +1.04 | +0.75 | n/a |
| vina | consensus | +1.38 | +0.89 | n/a |

## 3. Is the Uni-Dock pose search worse? Best Vina-type energy of the same molecules (kcal/mol, lower = better)

Mean over the molecules of the energy of the first pose; difference = engine minus Uni-Dock (negative = the slower engine finds a lower energy). GNINA's energy is the minimised Vina-type energy of its CNN-ranked first pose, so it need not be the lowest.

| protein | set | n | Uni-Dock | GNINA | Vina CPU | GNINA - Uni-Dock | Vina - Uni-Dock | Spearman Uni-Dock with Vina CPU (GNINA) |
|---|---|---|---|---|---|---|---|---|
| her2 | benchmark | 80 | -8.90 | -7.09 | -9.51 | +1.81 | -0.61 | 0.92 (0.71) |
| her2 | loop + prior subset | 80 | -8.88 | -8.04 | -8.89 | +0.83 | -0.02 | 1.00 (0.74) |
| cdk6 | benchmark | 80 | -8.61 | -8.29 | -8.90 | +0.32 | -0.29 | 0.87 (0.54) |
| cdk6 | loop + prior subset | 80 | -7.89 | -7.64 | -7.95 | +0.25 | -0.06 | 0.99 (0.86) |
| egfr | benchmark | 80 | -8.19 | n/a | n/a | n/a | n/a | n/a (n/a) |
| egfr | loop + prior subset | 80 | -7.58 | n/a | n/a | n/a | n/a | n/a (n/a) |
| akt1 | benchmark | 80 | -8.62 | n/a | n/a | n/a | n/a | n/a (n/a) |
| esr1 | benchmark | 80 | 6.10 | n/a | n/a | n/a | n/a | n/a (n/a) |
| parp1 | benchmark | 80 | -10.15 | -9.65 | -10.45 | +0.50 | -0.30 | 0.79 (0.43) |
