# Selectivity contrast of the docking oracle

z-scores per protein (mean / sd of the prior playouts on that protein); contrast = z(HER2) - mean z(control proteins). Higher = better. Same labels as `protein_swap.py` (`EXPERIMENTS.md` 3.24).

## 1. Does the contrast separate known HER2 binders from decoys better than the HER2 score? (80 molecules)

AUROC [95 % interval]; in brackets after the slash: size removed. Potency = Spearman with pChEMBL among the 40 binders.

| scorer | score | AUROC | size removed | potency (binders) |
|---|---|---|---|---|
| binding_consensus | HER2 alone | 0.84 [0.74, 0.92] | 0.82 | 0.31 |
| binding_consensus | HER2 - CDK6 | 0.72 [0.62, 0.83] | 0.72 | 0.07 |
| binding_consensus | HER2 - AKT1 | 0.80 [0.70, 0.88] | 0.78 | 0.35 |
| binding_consensus | HER2 - CDK6+AKT1 | 0.81 [0.70, 0.90] | 0.79 | 0.29 |
| binding_consensus | HER2 - EGFR (relative) | 0.80 [0.67, 0.89] | 0.77 | 0.42 |
| binding_consensus | HER2 - ESR1+AR+PARP1 | 0.86 [0.76, 0.94] | 0.85 | 0.26 |
| unidock_cnn_affinity | HER2 alone | 0.80 [0.68, 0.89] | 0.78 | 0.46 |
| unidock_cnn_affinity | HER2 - CDK6 | 0.49 [0.37, 0.63] | 0.50 | 0.19 |
| unidock_cnn_affinity | HER2 - AKT1 | 0.70 [0.58, 0.81] | 0.70 | 0.39 |
| unidock_cnn_affinity | HER2 - CDK6+AKT1 | 0.63 [0.53, 0.75] | 0.63 | 0.31 |
| unidock_cnn_affinity | HER2 - EGFR (relative) | 0.69 [0.57, 0.81] | 0.65 | 0.44 |
| unidock_cnn_affinity | HER2 - ESR1+AR+PARP1 | 0.67 [0.56, 0.79] | 0.66 | 0.34 |
| genscore_mean | HER2 alone | 0.85 [0.75, 0.93] | 0.83 | 0.30 |
| genscore_mean | HER2 - CDK6 | 0.76 [0.65, 0.86] | 0.75 | 0.17 |
| genscore_mean | HER2 - AKT1 | 0.86 [0.77, 0.94] | 0.83 | 0.27 |
| genscore_mean | HER2 - CDK6+AKT1 | 0.85 [0.75, 0.93] | 0.82 | 0.24 |
| genscore_mean | HER2 - EGFR (relative) | 0.81 [0.71, 0.92] | 0.79 | 0.43 |
| genscore_mean | HER2 - ESR1+AR+PARP1 | 0.90 [0.83, 0.96] | 0.88 | 0.30 |
| unidock_affinity | HER2 alone | 0.66 [0.54, 0.77] | 0.70 | 0.33 |
| unidock_affinity | HER2 - CDK6 | 0.57 [0.46, 0.69] | 0.65 | -0.02 |
| unidock_affinity | HER2 - AKT1 | 0.62 [0.49, 0.74] | 0.67 | 0.08 |
| unidock_affinity | HER2 - CDK6+AKT1 | 0.59 [0.46, 0.72] | 0.65 | 0.02 |
| unidock_affinity | HER2 - EGFR (relative) | 0.60 [0.49, 0.74] | 0.66 | 0.13 |
| unidock_affinity | HER2 - ESR1+AR+PARP1 | 0.75 [0.64, 0.85] | 0.75 | 0.43 |

## 2. The loop's molecules against the prior playouts

Mean z of the HER2 score and of the contrast (HER2 - mean of CDK6 and AKT1) in each set, and the share of the set whose contrast exceeds +0.5 / +1.0 sd. Size-matched difference = optimised - prior within 5 bins of heavy atoms, in sd of the prior.

| scorer | set | n | mean z HER2 | mean z contrast | share contrast > 0.5 | share contrast > 1.0 |
|---|---|---|---|---|---|---|
| binding_consensus | prior | 250 | +0.00 | +0.00 | 24% | 13% |
| binding_consensus | optimised | 250 | +1.56 | -0.26 | 28% | 17% |
| unidock_cnn_affinity | prior | 250 | +0.00 | +0.00 | 21% | 9% |
| unidock_cnn_affinity | optimised | 250 | +1.51 | -0.05 | 25% | 10% |
| genscore_mean | prior | 250 | +0.00 | +0.00 | 29% | 16% |
| genscore_mean | optimised | 250 | +1.37 | +0.16 | 42% | 26% |
| unidock_affinity | prior | 250 | +0.00 | +0.00 | 22% | 1% |
| unidock_affinity | optimised | 250 | +1.67 | +0.19 | 23% | 2% |

Size-matched gain of the loop's molecules over the prior, in sd of the prior:

| scorer | on HER2 | on the contrast HER2 - (CDK6, AKT1) |
|---|---|---|
| binding_consensus | +1.12 | -0.47 |
| unidock_cnn_affinity | +0.93 | -0.22 |
| genscore_mean | +0.95 | -0.15 |
| unidock_affinity | +1.46 | +0.47 |

## 3. The loop's molecules ranked by HER2 score or by selectivity (consensus, 250 molecules)

- Spearman of z(HER2) with the contrast: 0.35; of the contrast with heavy atoms 0.21 (HER2 score with heavy atoms 0.38).
- Overlap of the top 25 by HER2 score and the top 25 by contrast: 7 molecules.
- Molecules with z(HER2) > 1 (HER2-good): 207; of them with contrast > 0 (better on HER2 than on CDK6 / AKT1): 102; contrast > 1: 40.
- Mean z of the top 25 by contrast: HER2 +2.01, CDK6 +0.11, AKT1 -0.13, EGFR +2.17; heavy atoms 25.1 (all optimised: 24.6).

## 4. Noise

Spearman of the buffer's HER2 `binding_consensus` with the rerun, optimised molecules only (a narrow range): 0.94 (n = 250). The other proteins were run once, so the noise of the contrast is at least that of two such labels.

## 5. Does the selectivity replicate on proteins that played no part in the selection? (consensus, the loop's 250 molecules)

Mean z on each protein of subsets chosen with HER2 and CDK6 only. A really HER2-selective subset should stay high on EGFR (HER2's relative) and lower on the unrelated proteins.

| subset | her2 | egfr | cdk6 | akt1 | esr1 | ar | parp1 |
|---|---|---|---|---|---|---|---|
| all 250 | +1.56 | +1.86 | +1.99 | +1.65 | +0.99 | +0.86 | +0.99 |
| top 40 by HER2 z | +2.60 | +1.87 | +2.43 | +1.80 | +0.97 | +0.66 | +1.34 |
| top 40 by HER2 - CDK6 | +1.86 | +2.00 | -0.09 | +1.07 | +0.83 | +0.54 | +0.69 |
| bottom 40 by HER2 - CDK6 | +1.26 | +1.90 | +4.26 | +2.12 | +1.01 | +0.92 | +1.37 |
| HER2-good (z > 1), most selective third vs CDK6 (n = 69) | +1.87 | +1.86 | +0.39 | +1.55 | +0.88 | +0.65 | +0.95 |
| HER2-good, least selective third (n = 69) | +1.67 | +1.81 | +3.70 | +2.04 | +1.09 | +1.05 | +1.20 |

Spearman between the molecules' z on HER2 and on EGFR 0.05, CDK6 0.08, AKT1 0.10, ESR1 0.04; EGFR with CDK6 0.01. Contrast HER2 - CDK6 against HER2 - AKT1: 0.24, against HER2 - ESR1: 0.31.
