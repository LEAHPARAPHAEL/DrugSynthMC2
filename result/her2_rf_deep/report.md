# GNRPA guided by a forest fitted on HER2 ligands

Training: 2231 ChEMBL HER2 ligands; scaffold CV {'n': 2231, 'scaffolds': 913, 'spearman': 0.8031477194487586, 'spearman_heavy_atoms': 0.431436041183497, 'rmse': 0.7145117480406169, 'auroc_potent_ge7': 0.8891292577516944, 'pred_sd': 0.8511468192667456, 'label_sd': 1.1855934632140055}

Searches: {'searches': 48, 'searches_failed': 0, 'pool_restarts': 0, 'search_seconds_mean': 87.24142816166083, 'search_seconds_max': 256.2207679748535, 'searches_cut': 0, 'wall_seconds': 541.4357032775879}

Mean diversity inside one search 0.521; between the 48 searches' own results 0.664 (share of result pairs with Tanimoto >= 0.5: 0.075)

| index | GNRPA + forest (all harvested) | GNRPA + forest (searches' results) | prior playouts (no learning) | known ligands pChEMBL >= 7 (in-sample for the forest) | docking campaign run B, top 400 by label |
|---|---|---|---|---|---|
| n | 423.000 | 47.000 | 800.000 | 1059.000 | 400.000 |
| heavy_atoms_median | 23.000 | 23.000 | 20.000 | 36.000 | 31.000 |
| rf_pred_median | 6.537 | 6.605 | 5.400 | 7.604 | 5.802 |
| rf_pred_p90 | 6.717 | 6.793 | 5.848 | 8.263 | 6.245 |
| rf_pred_ge7 | 0.007 | 0.021 | 0.000 | 0.902 | 0.000 |
| rf_std_median | 0.979 | 0.940 | 0.976 | 0.409 | 1.075 |
| sa_median | 2.010 | 1.998 | 2.791 | 2.932 | 2.468 |
| qed_median | 0.639 | 0.640 | 0.622 | 0.327 | 0.395 |
| reward_median | 0.741 | 0.781 | 0.243 | 0.372 | 0.368 |
| internal_diversity | 0.694 | 0.666 | 0.885 | 0.773 | 0.839 |
| scaffolds_per_molecule | 0.596 | 0.723 | 0.668 | 0.515 | 0.998 |
| top_scaffold_share | 0.069 | 0.149 | 0.190 | 0.045 | 0.005 |
| nn_potent_median | 0.342 | 0.369 | 0.200 | 1.000 | 0.236 |
| nn_potent_ge0.4 | 0.217 | 0.340 | 0.004 | 1.000 | 0.005 |
| nn_potent_ge0.6 | 0.002 | 0.000 | 0.000 | 1.000 | 0.000 |
| nn_all_median | 0.370 | 0.392 | 0.233 | 1.000 | 0.261 |
| novel_vs_all_lt0.4 | 0.697 | 0.511 | 0.988 | 0.000 | 0.978 |
| grp:4-anilinoquinazoline | 0.210 | 0.213 | 0.000 | 0.427 | 0.007 |
| grp:4-anilinoquinoline(-3-carbonitrile) | 0.000 | 0.000 | 0.000 | 0.013 | 0.005 |
| grp:fused pyrimidine (any, aromatic) | 0.019 | 0.000 | 0.004 | 0.295 | 0.007 |
| grp:pyrrolo/thieno-pyrimidine | 0.007 | 0.000 | 0.000 | 0.059 | 0.000 |
| grp:pyrrolotriazine | 0.000 | 0.000 | 0.000 | 0.045 | 0.003 |
| grp:aminopyrimidine | 0.090 | 0.043 | 0.034 | 0.020 | 0.090 |
| grp:aryl-NH-aryl | 0.929 | 0.936 | 0.060 | 0.770 | 0.325 |
| grp:3-Cl-4-F-aniline | 0.002 | 0.000 | 0.000 | 0.080 | 0.000 |
| grp:halo-aryl | 0.270 | 0.255 | 0.312 | 0.650 | 0.345 |
| grp:pyridine | 0.210 | 0.170 | 0.236 | 0.212 | 0.573 |
| grp:triazine | 0.147 | 0.170 | 0.019 | 0.000 | 0.052 |
| grp:nitrile | 0.000 | 0.000 | 0.021 | 0.025 | 0.005 |
| grp:acrylamide | 0.000 | 0.000 | 0.009 | 0.357 | 0.000 |
| grp:amide | 0.274 | 0.277 | 0.231 | 0.650 | 0.147 |
| grp:urea | 0.045 | 0.000 | 0.021 | 0.018 | 0.010 |
| grp:sulfonamide | 0.002 | 0.000 | 0.106 | 0.013 | 0.163 |
| grp:ester | 0.007 | 0.000 | 0.106 | 0.014 | 0.070 |
| grp:nitro | 0.000 | 0.000 | 0.091 | 0.001 | 0.022 |
| grp:carboxylic acid | 0.047 | 0.064 | 0.071 | 0.003 | 0.015 |
| grp:alkyne | 0.000 | 0.000 | 0.006 | 0.101 | 0.005 |
| grp:basic amine | 0.012 | 0.000 | 0.220 | 0.522 | 0.018 |
| rings_mean | 3.404 | 3.468 | 2.210 | 4.782 | 4.532 |
| aromatic_rings_mean | 3.404 | 3.468 | 1.949 | 3.909 | 4.508 |

## Best 20

| smiles | reward | rf_pchembl | rf_std | sa | qed | heavy | nn_similarity | nn_smiles | nn_pchembl |
|---|---|---|---|---|---|---|---|---|---|
| Fc1cccc2c(Nc3cccc(Nc4ccccc4)c3)ncnc12 | 0.88 | 6.89 | 1.00 | 2.00 | 0.54 | 25 | 0.37 | COc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OC | 5.27 |
| Cc1cc2c(Nc3ccccc3)ncnc2cn1 | 0.88 | 6.90 | 0.93 | 2.03 | 0.74 | 18 | 0.48 | C=CC(=O)Nc1cc2c(Nc3cccc(C)c3)ncnc2cn1 | 8.06 |
| Cc1cccc(Nc2ncnc3cccc(F)c23)c1 | 0.87 | 6.85 | 0.92 | 1.96 | 0.75 | 19 | 0.48 | C=CC(=O)Nc1cc2c(Nc3cccc(C)c3)ncnc2cn1 | 8.06 |
| Cc1cccc(Nc2ncnc3c(F)cccc23)c1 | 0.87 | 6.85 | 0.96 | 1.95 | 0.75 | 19 | 0.48 | C=CC(=O)Nc1cc2c(Nc3cccc(C)c3)ncnc2cn1 | 8.06 |
| Clc1cccc(Nc2cccc3c(Nc4ccccc4)ncnc23)c1 | 0.86 | 6.79 | 0.89 | 1.98 | 0.49 | 25 | 0.46 | Clc1cccc(Nc2ccnc3[nH]c4ccccc4c23)c1 | 7.18 |
| Fc1cccc2ncnc(Nc3ccc4ncnc(Nc5ccccc5)c4c3)c12 | 0.85 | 7.08 | 0.86 | 2.26 | 0.44 | 29 | 0.46 | Oc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.58 |
| Oc1ccc(Nc2ncnc3cccc(F)c23)cc1 | 0.85 | 6.80 | 0.95 | 2.01 | 0.69 | 19 | 0.41 | Oc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.58 |
| NC(=O)Nc1ncnc2ccc(Nc3ccccc3)cc12 | 0.85 | 6.80 | 0.91 | 2.02 | 0.69 | 21 | 0.52 | C=CC(=O)Nc1ccc2ncnc(Nc3ccc(Oc4ccccc4)cc3)c2c1 | 8.07 |
| O=C(O)Cc1cc(Nc2ncnc3ccccc23)ccc1Cl | 0.85 | 6.80 | 0.90 | 2.02 | 0.77 | 22 | 0.45 | CC(=O)Nc1ccc2ncnc(Nc3ccc(OCc4ccccn4)c(Cl)c3)c2c1 | 7.80 |
| c1ccc(Nc2cccc3ncnc(Nc4ccccc4)c23)cc1 | 0.84 | 6.76 | 0.94 | 1.93 | 0.55 | 24 | 0.38 | COc1cccc2ncnc(Nc3ccc(OCc4ccccn4)c(Cl)c3)c12 | 7.62 |
| c1ccc(-c2cccc3ncnc(Nc4ccc5ccccc5c4)c23)cc1 | 0.84 | 6.75 | 0.92 | 1.97 | 0.42 | 27 | 0.39 | COc1cccc2ncnc(Nc3ccc(OCc4ccccn4)c(Cl)c3)c12 | 7.62 |
| Clc1cc(Nc2ncnc3ccccc23)ccc1-c1ccccc1 | 0.84 | 6.75 | 0.96 | 1.83 | 0.52 | 24 | 0.44 | COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC | 7.62 |
| Clc1cccc(Nc2ccc3c(Nc4ccccc4)ncnc3c2)c1 | 0.83 | 6.74 | 0.93 | 1.93 | 0.49 | 25 | 0.48 | C=CC(=O)Nc1ccc2c(Nc3cccc(Br)c3)ncnc2c1 | 7.14 |
| c1ccc(NCCOc2cccc3ncnc(Nc4ccccc4)c23)cc1 | 0.83 | 6.75 | 0.95 | 2.02 | 0.46 | 27 | 0.44 | COc1cc2ncnc(NCCOc3ccccc3F)c2cc1OC | 5.06 |
| Cc1cc(Nc2ccccc2)cc2c(Nc3ccccc3)ncnc12 | 0.83 | 6.71 | 0.88 | 1.99 | 0.53 | 25 | 0.40 | COc1cc2ncnc(Nc3ccc(OCc4ccccn4)c(C)c3)c2cc1OC | 7.25 |
| Cc1ccc(Nc2ncnc(Nc3ccccc3)c2N)cc1 | 0.83 | 6.70 | 0.85 | 1.86 | 0.68 | 22 | 0.36 | COc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.51 |
| Cc1ccc(Nc2ncnc(N)c2Nc2cccc(C)c2)cc1 | 0.83 | 6.85 | 0.85 | 2.14 | 0.67 | 23 | 0.43 | C=CC(=O)Nc1ccc2ncnc(Nc3cccc(C)c3)c2c1 | 8.66 |
| Cc1cccc2c1ccc1c(Nc3ccc4ccccc4c3)ncnc12 | 0.83 | 6.82 | 0.96 | 2.09 | 0.40 | 26 | 0.45 | COc1ccc2c(Nc3ccc(Oc4cccc5ccc(C)nc45)c(C)c3)ncnc2c1 | 6.62 |
| Clc1cccc2ncnc(Nc3ccc4c(Nc5ccccc5)ncnc4c3)c12 | 0.83 | 7.02 | 0.89 | 2.28 | 0.40 | 29 | 0.48 | COc1cccc2ncnc(Nc3ccc(OCc4ccccn4)c(Cl)c3)c12 | 7.62 |
| c1ccc2cc3cc(Nc4ncnc5ccccc45)ccc3cc2c1 | 0.83 | 6.69 | 0.80 | 1.96 | 0.43 | 25 | 0.44 | Oc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.58 |
