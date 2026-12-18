# Protein swap of the docking oracle

Oracle chain of `configs/campaign_sample_net4.yml`; columns: Uni-Dock Vina-type affinity (sign flipped so higher = better), GNINA CNN affinity on the Uni-Dock pose, GenScore mean, consensus = min of the two normalised components. All values below are utilities (higher = better).

## 1. Binders vs decoys of the HER2 benchmark (80 molecules)

AUROC (95 % bootstrap), AUROC after removing the linear effect of heavy atoms, potency = Spearman with pChEMBL among the 40 binders. Heavy-atom count alone is the control.

| protein | scorer | n | AUROC | interval | size removed | potency (binders) | mean binders | mean decoys |
|---|---|---|---|---|---|---|---|---|
| (none) | heavy atoms | 80 | 0.61 | | | 0.18 | | |
| her2 | unidock_affinity | 80 | 0.66 | [0.53, 0.77] | 0.70 | 0.33 | 9.41 | 8.39 |
| her2 | unidock_cnn_affinity | 80 | 0.80 | [0.68, 0.89] | 0.78 | 0.46 | 7.77 | 6.84 |
| her2 | genscore_mean | 80 | 0.85 | [0.76, 0.93] | 0.83 | 0.30 | 53.95 | 32.61 |
| her2 | binding_consensus | 80 | 0.84 | [0.75, 0.92] | 0.82 | 0.31 | 0.60 | 0.31 |
| akt1 | unidock_affinity | 80 | 0.57 | [0.44, 0.70] | 0.64 | 0.33 | 9.04 | 8.20 |
| akt1 | unidock_cnn_affinity | 80 | 0.51 | [0.39, 0.64] | 0.50 | -0.19 | 5.74 | 5.69 |
| akt1 | genscore_mean | 80 | 0.46 | [0.33, 0.58] | 0.48 | 0.11 | 22.40 | 24.11 |
| akt1 | binding_consensus | 80 | 0.49 | [0.34, 0.62] | 0.51 | -0.18 | 0.14 | 0.15 |
| ar | unidock_affinity | 80 | 0.37 | [0.26, 0.49] | 0.44 | -0.21 | -3.95 | -2.39 |
| ar | unidock_cnn_affinity | 80 | 0.65 | [0.53, 0.77] | 0.65 | -0.17 | 7.10 | 6.72 |
| ar | genscore_mean | 80 | 0.39 | [0.27, 0.52] | 0.42 | -0.01 | 23.81 | 25.52 |
| ar | binding_consensus | 80 | 0.45 | [0.31, 0.58] | 0.47 | -0.00 | 0.20 | 0.21 |
| cdk6 | unidock_affinity | 80 | 0.67 | [0.55, 0.79] | 0.69 | 0.42 | 8.98 | 8.24 |
| cdk6 | unidock_cnn_affinity | 80 | 0.70 | [0.58, 0.81] | 0.67 | 0.09 | 6.42 | 5.79 |
| cdk6 | genscore_mean | 80 | 0.57 | [0.45, 0.71] | 0.54 | 0.08 | 23.51 | 21.65 |
| cdk6 | binding_consensus | 80 | 0.61 | [0.49, 0.73] | 0.57 | 0.09 | 0.17 | 0.13 |
| egfr | unidock_affinity | 80 | 0.66 | [0.54, 0.77] | 0.68 | 0.22 | 8.33 | 8.04 |
| egfr | unidock_cnn_affinity | 80 | 0.62 | [0.49, 0.73] | 0.61 | 0.03 | 6.57 | 6.24 |
| egfr | genscore_mean | 80 | 0.49 | [0.37, 0.63] | 0.50 | -0.07 | 23.14 | 21.61 |
| egfr | binding_consensus | 80 | 0.53 | [0.40, 0.65] | 0.53 | -0.08 | 0.18 | 0.15 |
| esr1 | unidock_affinity | 80 | 0.29 | [0.19, 0.39] | 0.34 | -0.21 | -8.39 | -3.80 |
| esr1 | unidock_cnn_affinity | 80 | 0.69 | [0.56, 0.80] | 0.69 | 0.11 | 6.79 | 6.24 |
| esr1 | genscore_mean | 80 | 0.33 | [0.23, 0.45] | 0.32 | 0.24 | 25.70 | 28.14 |
| esr1 | binding_consensus | 80 | 0.56 | [0.45, 0.69] | 0.55 | 0.28 | 0.22 | 0.19 |
| parp1 | unidock_affinity | 80 | 0.52 | [0.39, 0.65] | 0.56 | 0.32 | 10.14 | 10.16 |
| parp1 | unidock_cnn_affinity | 80 | 0.53 | [0.39, 0.66] | 0.51 | 0.14 | 5.94 | 5.83 |
| parp1 | genscore_mean | 80 | 0.42 | [0.29, 0.54] | 0.41 | 0.11 | 20.92 | 22.53 |
| parp1 | binding_consensus | 80 | 0.43 | [0.31, 0.57] | 0.42 | 0.14 | 0.13 | 0.15 |

## 2a. Generated molecules, prior playouts (n = 250): agreement with the same oracle on HER2

Spearman of the score against the protein with the HER2 score (a high value = the scorer ranks these molecules the same way whatever the protein, i.e. a ligand property); `size` = Spearman of the score with heavy atoms.

| protein | scorer | n | Spearman with HER2 | size removed | Spearman with heavy atoms |
|---|---|---|---|---|---|
| her2 | unidock_affinity | 250 |  |  | 0.34 |
| her2 | unidock_cnn_affinity | 250 |  |  | 0.82 |
| her2 | genscore_mean | 250 |  |  | 0.79 |
| her2 | binding_consensus | 250 |  |  | 0.80 |
| akt1 | unidock_affinity | 250 | 0.67 | 0.69 | 0.69 |
| akt1 | unidock_cnn_affinity | 250 | 0.64 | 0.29 | 0.69 |
| akt1 | genscore_mean | 250 | 0.17 | 0.14 | 0.14 |
| akt1 | binding_consensus | 250 | 0.52 | 0.22 | 0.54 |
| ar | unidock_affinity | 250 | 0.50 | 0.63 | -0.23 |
| ar | unidock_cnn_affinity | 250 | 0.74 | 0.47 | 0.71 |
| ar | genscore_mean | 250 | 0.66 | 0.26 | 0.72 |
| ar | binding_consensus | 250 | 0.71 | 0.21 | 0.76 |
| cdk6 | unidock_affinity | 250 | 0.78 | 0.80 | 0.62 |
| cdk6 | unidock_cnn_affinity | 250 | 0.64 | 0.42 | 0.59 |
| cdk6 | genscore_mean | 250 | 0.46 | 0.20 | 0.46 |
| cdk6 | binding_consensus | 250 | 0.58 | 0.33 | 0.51 |
| egfr | unidock_affinity | 250 | 0.72 | 0.74 | 0.69 |
| egfr | unidock_cnn_affinity | 250 | 0.81 | 0.48 | 0.79 |
| egfr | genscore_mean | 250 | 0.66 | 0.40 | 0.60 |
| egfr | binding_consensus | 250 | 0.76 | 0.40 | 0.70 |
| esr1 | unidock_affinity | 250 | 0.45 | 0.56 | -0.21 |
| esr1 | unidock_cnn_affinity | 250 | 0.72 | 0.50 | 0.66 |
| esr1 | genscore_mean | 250 | 0.62 | 0.26 | 0.67 |
| esr1 | binding_consensus | 250 | 0.66 | 0.26 | 0.68 |
| parp1 | unidock_affinity | 250 | 0.56 | 0.64 | 0.86 |
| parp1 | unidock_cnn_affinity | 250 | 0.62 | 0.23 | 0.64 |
| parp1 | genscore_mean | 250 | 0.20 | -0.01 | 0.30 |
| parp1 | binding_consensus | 250 | 0.47 | 0.14 | 0.55 |

## 2b. Generated molecules, molecules of the loop's last rounds (n = 250): agreement with the same oracle on HER2

Spearman of the score against the protein with the HER2 score (a high value = the scorer ranks these molecules the same way whatever the protein, i.e. a ligand property); `size` = Spearman of the score with heavy atoms.

| protein | scorer | n | Spearman with HER2 | size removed | Spearman with heavy atoms |
|---|---|---|---|---|---|
| her2 | unidock_affinity | 250 |  |  | 0.35 |
| her2 | unidock_cnn_affinity | 250 |  |  | 0.39 |
| her2 | genscore_mean | 250 |  |  | 0.35 |
| her2 | binding_consensus | 250 |  |  | 0.38 |
| akt1 | unidock_affinity | 250 | 0.59 | 0.53 | 0.52 |
| akt1 | unidock_cnn_affinity | 250 | 0.19 | 0.21 | 0.02 |
| akt1 | genscore_mean | 250 | 0.04 | 0.07 | -0.07 |
| akt1 | binding_consensus | 250 | 0.10 | 0.12 | -0.01 |
| ar | unidock_affinity | 250 | -0.15 | -0.02 | -0.48 |
| ar | unidock_cnn_affinity | 250 | 0.21 | 0.21 | 0.03 |
| ar | genscore_mean | 250 | -0.01 | 0.02 | -0.16 |
| ar | binding_consensus | 250 | -0.01 | 0.02 | -0.16 |
| cdk6 | unidock_affinity | 250 | 0.60 | 0.53 | 0.34 |
| cdk6 | unidock_cnn_affinity | 250 | 0.20 | 0.16 | 0.12 |
| cdk6 | genscore_mean | 250 | 0.09 | 0.09 | 0.00 |
| cdk6 | binding_consensus | 250 | 0.08 | 0.10 | -0.01 |
| egfr | unidock_affinity | 250 | 0.42 | 0.34 | 0.48 |
| egfr | unidock_cnn_affinity | 250 | 0.27 | 0.13 | 0.38 |
| egfr | genscore_mean | 250 | 0.06 | 0.04 | 0.09 |
| egfr | binding_consensus | 250 | 0.05 | 0.03 | 0.12 |
| esr1 | unidock_affinity | 250 | -0.25 | -0.19 | -0.39 |
| esr1 | unidock_cnn_affinity | 250 | 0.15 | 0.13 | 0.08 |
| esr1 | genscore_mean | 250 | 0.05 | 0.02 | 0.11 |
| esr1 | binding_consensus | 250 | 0.04 | 0.01 | 0.10 |
| parp1 | unidock_affinity | 250 | 0.52 | 0.45 | 0.70 |
| parp1 | unidock_cnn_affinity | 250 | 0.18 | 0.14 | 0.05 |
| parp1 | genscore_mean | 250 | 0.16 | 0.11 | 0.12 |
| parp1 | binding_consensus | 250 | 0.19 | 0.16 | 0.11 |

## 3. What did the loop learn? Optimised molecules against prior playouts, on every protein

Mean utility difference optimised - prior, after matching heavy atoms (the optimised molecules are compared with the prior molecules of the same size, 5 bins of heavy atoms), in units of the prior's standard deviation. The loop trained on HER2 only: a gain on an unrelated protein is a protein-independent ligand property.

| protein | scorer | gain (size matched) | gain / sd of prior | raw gain |
|---|---|---|---|---|
| her2 | unidock_affinity | +2.062 | +1.46 | +2.367 |
| her2 | unidock_cnn_affinity | +1.138 | +0.93 | +1.840 |
| her2 | genscore_mean | +8.330 | +0.95 | +12.041 |
| her2 | binding_consensus | +0.160 | +1.12 | +0.222 |
| akt1 | unidock_affinity | +0.947 | +0.87 | +1.511 |
| akt1 | unidock_cnn_affinity | +0.730 | +0.90 | +1.086 |
| akt1 | genscore_mean | +6.034 | +0.89 | +6.246 |
| akt1 | binding_consensus | +0.131 | +1.41 | +0.153 |
| ar | unidock_affinity | -0.363 | -0.13 | -0.844 |
| ar | unidock_cnn_affinity | +0.812 | +0.74 | +1.454 |
| ar | genscore_mean | +1.066 | +0.16 | +4.891 |
| ar | binding_consensus | +0.025 | +0.21 | +0.103 |
| cdk6 | unidock_affinity | +1.231 | +1.10 | +1.770 |
| cdk6 | unidock_cnn_affinity | +1.263 | +1.41 | +1.592 |
| cdk6 | genscore_mean | +6.957 | +1.30 | +7.993 |
| cdk6 | binding_consensus | +0.143 | +1.77 | +0.161 |
| egfr | unidock_affinity | +0.982 | +0.93 | +1.579 |
| egfr | unidock_cnn_affinity | +0.918 | +0.86 | +1.550 |
| egfr | genscore_mean | +6.478 | +1.19 | +8.693 |
| egfr | binding_consensus | +0.116 | +1.39 | +0.154 |
| esr1 | unidock_affinity | -2.350 | -0.81 | -2.657 |
| esr1 | unidock_cnn_affinity | +0.977 | +0.84 | +1.583 |
| esr1 | genscore_mean | +2.124 | +0.31 | +5.388 |
| esr1 | binding_consensus | +0.062 | +0.47 | +0.130 |
| parp1 | unidock_affinity | +0.776 | +0.52 | +1.711 |
| parp1 | unidock_cnn_affinity | +0.733 | +0.78 | +1.056 |
| parp1 | genscore_mean | +2.337 | +0.29 | +3.356 |
| parp1 | binding_consensus | +0.071 | +0.79 | +0.088 |

Test-retest on HER2: Spearman of the buffer's `binding_consensus` with today's rerun = 0.97 (n = 500); no protein can agree with HER2 better than this.
