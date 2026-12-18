# Fine-tuning test: androgen receptor (seeds [0, 1, 2, 3], mean +- sd over the seeds)

## Training data: ChEMBL ligands only

**Spearman (test ligands)**

| model | n = 100 | n = 300 | n = 1000 | all (about 1 800) |
|---|---|---|---|---|
| BALM zero-shot | 0.08 +- 0.06 | 0.08 +- 0.06 | 0.08 +- 0.06 | 0.08 +- 0.06 |
| BALM, projection only (paper protocol) | 0.08 +- 0.06 | 0.08 +- 0.06 | 0.08 +- 0.06 | 0.08 +- 0.07 |
| BALM, projection only, higher lr | 0.08 +- 0.06 | 0.08 +- 0.06 | 0.08 +- 0.07 | 0.08 +- 0.07 |
| BALM fine-tuned | 0.20 +- 0.09 | 0.32 +- 0.12 | 0.46 +- 0.17 | 0.50 +- 0.18 |
| ChemBERTa, no BindingDB | 0.35 +- 0.07 | 0.42 +- 0.04 | 0.55 +- 0.08 | 0.63 +- 0.05 |
| same network, random init | 0.03 +- 0.01 | 0.16 +- 0.15 | 0.41 +- 0.08 | 0.37 +- 0.18 |
| random forest on ECFP4 | 0.44 +- 0.06 | 0.57 +- 0.03 | 0.65 +- 0.02 | 0.68 +- 0.02 |
| ridge on frozen BALM embedding | 0.09 +- 0.13 | 0.23 +- 0.03 | 0.28 +- 0.06 | 0.32 +- 0.06 |
| heavy atoms (control) | -0.13 +- 0.03 | -0.13 +- 0.03 | -0.13 +- 0.03 | -0.13 +- 0.03 |

**AUROC potent vs decoys**

| model | n = 100 | n = 300 | n = 1000 | all (about 1 800) |
|---|---|---|---|---|
| BALM zero-shot | 0.47 +- 0.02 | 0.47 +- 0.02 | 0.47 +- 0.02 | 0.47 +- 0.02 |
| BALM, projection only (paper protocol) | 0.48 +- 0.02 | 0.47 +- 0.02 | 0.48 +- 0.02 | 0.48 +- 0.02 |
| BALM, projection only, higher lr | 0.48 +- 0.02 | 0.47 +- 0.02 | 0.48 +- 0.02 | 0.47 +- 0.02 |
| BALM fine-tuned | 0.61 +- 0.08 | 0.70 +- 0.06 | 0.79 +- 0.05 | 0.84 +- 0.06 |
| ChemBERTa, no BindingDB | 0.80 +- 0.03 | 0.82 +- 0.02 | 0.86 +- 0.03 | 0.89 +- 0.02 |
| same network, random init | 0.51 +- 0.03 | 0.65 +- 0.13 | 0.85 +- 0.02 | 0.79 +- 0.12 |
| random forest on ECFP4 | 0.77 +- 0.03 | 0.86 +- 0.01 | 0.91 +- 0.01 | 0.94 +- 0.01 |
| ridge on frozen BALM embedding | 0.57 +- 0.07 | 0.65 +- 0.06 | 0.71 +- 0.02 | 0.74 +- 0.02 |
| heavy atoms (control) | 0.65 +- 0.03 | 0.65 +- 0.03 | 0.65 +- 0.03 | 0.65 +- 0.03 |

**AUROC potent vs weak**

| model | n = 100 | n = 300 | n = 1000 | all (about 1 800) |
|---|---|---|---|---|
| BALM zero-shot | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.55 +- 0.03 |
| BALM, projection only (paper protocol) | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.55 +- 0.03 |
| BALM, projection only, higher lr | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.55 +- 0.03 |
| BALM fine-tuned | 0.61 +- 0.05 | 0.70 +- 0.08 | 0.78 +- 0.10 | 0.81 +- 0.11 |
| ChemBERTa, no BindingDB | 0.74 +- 0.04 | 0.78 +- 0.03 | 0.85 +- 0.04 | 0.90 +- 0.02 |
| same network, random init | 0.51 +- 0.02 | 0.62 +- 0.11 | 0.78 +- 0.06 | 0.74 +- 0.12 |
| random forest on ECFP4 | 0.79 +- 0.04 | 0.87 +- 0.03 | 0.91 +- 0.02 | 0.93 +- 0.02 |
| ridge on frozen BALM embedding | 0.57 +- 0.09 | 0.65 +- 0.04 | 0.69 +- 0.05 | 0.71 +- 0.04 |
| heavy atoms (control) | 0.44 +- 0.02 | 0.44 +- 0.02 | 0.44 +- 0.02 | 0.44 +- 0.02 |

## Training data: ligands + the same number of DUD-E decoys (pKd 4)

**Spearman (test ligands)**

| model | n = 100 | n = 300 | n = 1000 | all (about 1 800) |
|---|---|---|---|---|
| BALM zero-shot | 0.08 +- 0.06 | 0.08 +- 0.06 | 0.08 +- 0.06 | 0.08 +- 0.06 |
| BALM, projection only (paper protocol) | 0.08 +- 0.07 | 0.08 +- 0.06 | 0.07 +- 0.06 | 0.08 +- 0.06 |
| BALM, projection only, higher lr | 0.08 +- 0.06 | 0.08 +- 0.06 | 0.07 +- 0.06 | 0.07 +- 0.05 |
| BALM fine-tuned | 0.33 +- 0.11 | 0.47 +- 0.07 | 0.57 +- 0.10 | 0.62 +- 0.05 |
| ChemBERTa, no BindingDB | 0.30 +- 0.08 | 0.44 +- 0.04 | 0.59 +- 0.04 | 0.64 +- 0.03 |
| same network, random init | 0.28 +- 0.07 | 0.32 +- 0.07 | 0.42 +- 0.12 | 0.40 +- 0.07 |
| random forest on ECFP4 | 0.46 +- 0.04 | 0.54 +- 0.08 | 0.65 +- 0.05 | 0.67 +- 0.03 |
| ridge on frozen BALM embedding | 0.17 +- 0.10 | 0.20 +- 0.08 | 0.22 +- 0.07 | 0.24 +- 0.10 |
| heavy atoms (control) | -0.13 +- 0.03 | -0.13 +- 0.03 | -0.13 +- 0.03 | -0.13 +- 0.03 |

**AUROC potent vs decoys**

| model | n = 100 | n = 300 | n = 1000 | all (about 1 800) |
|---|---|---|---|---|
| BALM zero-shot | 0.47 +- 0.02 | 0.47 +- 0.02 | 0.47 +- 0.02 | 0.47 +- 0.02 |
| BALM, projection only (paper protocol) | 0.48 +- 0.02 | 0.47 +- 0.02 | 0.48 +- 0.02 | 0.48 +- 0.02 |
| BALM, projection only, higher lr | 0.48 +- 0.02 | 0.48 +- 0.02 | 0.48 +- 0.02 | 0.48 +- 0.01 |
| BALM fine-tuned | 0.94 +- 0.02 | 0.98 +- 0.01 | 0.99 +- 0.01 | 1.00 +- 0.00 |
| ChemBERTa, no BindingDB | 0.95 +- 0.00 | 0.98 +- 0.01 | 1.00 +- 0.00 | 1.00 +- 0.00 |
| same network, random init | 0.93 +- 0.02 | 0.94 +- 0.02 | 0.95 +- 0.02 | 0.97 +- 0.01 |
| random forest on ECFP4 | 0.97 +- 0.01 | 0.98 +- 0.01 | 0.99 +- 0.00 | 0.99 +- 0.00 |
| ridge on frozen BALM embedding | 0.86 +- 0.03 | 0.88 +- 0.02 | 0.92 +- 0.01 | 0.92 +- 0.02 |
| heavy atoms (control) | 0.65 +- 0.03 | 0.65 +- 0.03 | 0.65 +- 0.03 | 0.65 +- 0.03 |

**AUROC potent vs weak**

| model | n = 100 | n = 300 | n = 1000 | all (about 1 800) |
|---|---|---|---|---|
| BALM zero-shot | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.55 +- 0.03 |
| BALM, projection only (paper protocol) | 0.55 +- 0.03 | 0.55 +- 0.02 | 0.54 +- 0.03 | 0.54 +- 0.03 |
| BALM, projection only, higher lr | 0.55 +- 0.03 | 0.55 +- 0.03 | 0.54 +- 0.02 | 0.54 +- 0.02 |
| BALM fine-tuned | 0.71 +- 0.06 | 0.80 +- 0.05 | 0.87 +- 0.06 | 0.90 +- 0.02 |
| ChemBERTa, no BindingDB | 0.71 +- 0.06 | 0.80 +- 0.04 | 0.89 +- 0.03 | 0.91 +- 0.01 |
| same network, random init | 0.70 +- 0.06 | 0.73 +- 0.06 | 0.78 +- 0.08 | 0.77 +- 0.05 |
| random forest on ECFP4 | 0.80 +- 0.03 | 0.85 +- 0.05 | 0.92 +- 0.03 | 0.92 +- 0.02 |
| ridge on frozen BALM embedding | 0.62 +- 0.07 | 0.64 +- 0.05 | 0.66 +- 0.05 | 0.66 +- 0.07 |
| heavy atoms (control) | 0.44 +- 0.02 | 0.44 +- 0.02 | 0.44 +- 0.02 | 0.44 +- 0.02 |
