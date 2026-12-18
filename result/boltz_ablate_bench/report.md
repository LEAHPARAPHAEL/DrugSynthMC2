# Boltz-2 on the HER2 benchmark with another protein

80 molecules (40 binders, 40 decoys). AUROC of the binder probability, 95 % bootstrap interval; potency = Spearman with the measured pChEMBL among the binders.

| condition | n | AUROC | interval | AUROC size removed | potency Spearman (binders) | mean prob binders | mean prob decoys | Spearman with the default labels |
|---|---|---|---|---|---|---|---|---|
| aff1_rec1_s50@cdk6_noMSA | 80 | 0.46 | [0.34, 0.58] | 0.48 | -0.17 | 0.158 | 0.188 | 0.30 |
| aff1_rec1_s50@esr1_lbd_noMSA | 80 | 0.18 | [0.10, 0.28] | 0.20 | -0.29 | 0.200 | 0.365 | -0.33 |
| aff1_rec1_s50@her2_noMSA | 80 | 0.96 | [0.90, 1.00] | 0.96 | 0.20 | 0.637 | 0.149 | 0.95 |
| default | 80 | 0.96 | [0.90, 1.00] | 0.95 | 0.16 | 0.552 | 0.136 | - |
