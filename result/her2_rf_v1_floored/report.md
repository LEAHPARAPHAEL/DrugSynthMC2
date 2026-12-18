# GNRPA guided by a forest fitted on HER2 ligands

Training: 2231 ChEMBL HER2 ligands; scaffold CV {'n': 2231, 'scaffolds': 913, 'spearman': 0.8031477194487586, 'spearman_heavy_atoms': 0.431436041183497, 'rmse': 0.7145117480406169, 'auroc_potent_ge7': 0.8891292577516944, 'pred_sd': 0.8511468192667456, 'label_sd': 1.1855934632140055}

Searches: {'searches': 48, 'searches_failed': 0, 'pool_restarts': 0, 'search_seconds_mean': 5.020580932497978, 'search_seconds_max': 11.519635200500488, 'searches_cut': 0, 'wall_seconds': 32.25106763839722}

Mean diversity inside one search 0.753; between the 48 searches' own results 0.837 (share of result pairs with Tanimoto >= 0.5: 0.002)

| index | GNRPA + forest (all harvested) | GNRPA + forest (searches' results) | prior playouts (no learning) | known ligands pChEMBL >= 7 (in-sample for the forest) | docking campaign run B, top 400 by label |
|---|---|---|---|---|---|
| n | 410.000 | 47.000 | 800.000 | 1059.000 | 400.000 |
| heavy_atoms_median | 15.000 | 14.000 | 20.000 | 36.000 | 31.000 |
| rf_pred_median | 5.157 | 5.177 | 5.400 | 7.604 | 5.802 |
| rf_pred_p90 | 6.338 | 6.511 | 5.848 | 8.263 | 6.245 |
| rf_pred_ge7 | 0.000 | 0.000 | 0.000 | 0.902 | 0.000 |
| rf_std_median | 0.797 | 0.831 | 0.976 | 0.409 | 1.075 |
| sa_median | 1.737 | 1.758 | 2.791 | 2.932 | 2.468 |
| qed_median | 0.672 | 0.653 | 0.622 | 0.327 | 0.395 |
| reward_median | 0.050 | 0.050 | 0.034 | 0.233 | 0.037 |
| internal_diversity | 0.836 | 0.839 | 0.885 | 0.773 | 0.839 |
| scaffolds_per_molecule | 0.417 | 0.617 | 0.668 | 0.515 | 0.998 |
| top_scaffold_share | 0.273 | 0.319 | 0.190 | 0.045 | 0.005 |
| nn_potent_median | 0.234 | 0.241 | 0.200 | 1.000 | 0.236 |
| nn_potent_ge0.4 | 0.010 | 0.021 | 0.004 | 1.000 | 0.005 |
| nn_potent_ge0.6 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| nn_all_median | 0.295 | 0.308 | 0.233 | 1.000 | 0.261 |
| novel_vs_all_lt0.4 | 0.956 | 0.915 | 0.988 | 0.000 | 0.978 |
| grp:4-anilinoquinazoline | 0.029 | 0.043 | 0.000 | 0.427 | 0.007 |
| grp:4-anilinoquinoline(-3-carbonitrile) | 0.002 | 0.021 | 0.000 | 0.013 | 0.005 |
| grp:fused pyrimidine (any, aromatic) | 0.002 | 0.000 | 0.004 | 0.295 | 0.007 |
| grp:pyrrolo/thieno-pyrimidine | 0.002 | 0.000 | 0.000 | 0.059 | 0.000 |
| grp:pyrrolotriazine | 0.000 | 0.000 | 0.000 | 0.045 | 0.003 |
| grp:aminopyrimidine | 0.046 | 0.064 | 0.034 | 0.020 | 0.090 |
| grp:aryl-NH-aryl | 0.232 | 0.319 | 0.060 | 0.770 | 0.325 |
| grp:3-Cl-4-F-aniline | 0.002 | 0.000 | 0.000 | 0.080 | 0.000 |
| grp:halo-aryl | 0.317 | 0.319 | 0.312 | 0.650 | 0.345 |
| grp:pyridine | 0.105 | 0.106 | 0.236 | 0.212 | 0.573 |
| grp:triazine | 0.010 | 0.000 | 0.019 | 0.000 | 0.052 |
| grp:nitrile | 0.000 | 0.000 | 0.021 | 0.025 | 0.005 |
| grp:acrylamide | 0.002 | 0.000 | 0.009 | 0.357 | 0.000 |
| grp:amide | 0.110 | 0.106 | 0.231 | 0.650 | 0.147 |
| grp:urea | 0.017 | 0.021 | 0.021 | 0.018 | 0.010 |
| grp:sulfonamide | 0.068 | 0.064 | 0.106 | 0.013 | 0.163 |
| grp:ester | 0.063 | 0.021 | 0.106 | 0.014 | 0.070 |
| grp:nitro | 0.102 | 0.085 | 0.091 | 0.001 | 0.022 |
| grp:carboxylic acid | 0.063 | 0.043 | 0.071 | 0.003 | 0.015 |
| grp:alkyne | 0.000 | 0.000 | 0.006 | 0.101 | 0.005 |
| grp:basic amine | 0.029 | 0.021 | 0.220 | 0.522 | 0.018 |
| rings_mean | 2.085 | 2.213 | 2.210 | 4.782 | 4.532 |
| aromatic_rings_mean | 2.061 | 2.191 | 1.949 | 3.909 | 4.508 |

## Best 20

| smiles | reward | rf_pchembl | rf_std | sa | qed | heavy | nn_similarity | nn_smiles | nn_pchembl |
|---|---|---|---|---|---|---|---|---|---|
| c1ccc(Nc2cccc3ncnc(Nc4ccccc4)c23)cc1 | 0.26 | 6.76 | 0.94 | 1.93 | 0.55 | 24 | 0.38 | COc1cccc2ncnc(Nc3ccc(OCc4ccccn4)c(Cl)c3)c12 | 7.62 |
| Nc1cccc2ncnc(Nc3ccccc3)c12 | 0.22 | 6.62 | 0.90 | 1.98 | 0.67 | 18 | 0.37 | COc1cccc2ncnc(Nc3ccc(OCc4ccccn4)c(Cl)c3)c12 | 7.62 |
| CNc1ncnc2ccc(Nc3ncnc(N)c3OC)cc12 | 0.19 | 6.69 | 0.91 | 2.53 | 0.67 | 22 | 0.43 | COc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.51 |
| Nc1ncnc(Nc2ccccc2)c1Nc1ccc(S)c(O)c1 | 0.19 | 6.66 | 0.83 | 2.55 | 0.47 | 23 | 0.38 | Nc1ncnc(Nc2ccc(OCc3ccccc3)c(Cl)c2)c1C(=O)O | 6.11 |
| NS(=O)(=O)c1c(Nc2ccccc2)ncnc1Nc1ccccc1 | 0.19 | 6.56 | 0.90 | 2.18 | 0.66 | 24 | 0.32 | NC1CCN(Cc2ccn3ncnc(Nc4ccccc4)c23)CC1 | 8.05 |
| c1ccc(CNc2ncncc2Nc2ccc3ccccc3c2)cc1 | 0.18 | 6.53 | 0.93 | 2.05 | 0.54 | 25 | 0.34 | Cc1ccn2ncnc(Nc3ccc4c(cnn4Cc4ccccc4)c3)c12 | 6.96 |
| Nc1ncnc(Nc2ccccc2)c1Nc1cc(O)c2ccccc2c1 | 0.17 | 6.54 | 0.88 | 2.32 | 0.44 | 26 | 0.36 | Oc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.58 |
| COc1cc(Nc2ncnc3ccccc23)ncn1 | 0.15 | 6.49 | 1.00 | 2.16 | 0.77 | 19 | 0.42 | COc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.51 |
| COc1ccc(Nc2nc(N)nc3[nH]ccc23)cc1Nc1ccccc1 | 0.14 | 6.50 | 1.06 | 2.28 | 0.44 | 26 | 0.46 | COc1cc(Nc2ncnc3[nH]ccc23)ccc1-c1nc2ccccc2s1 | 5.80 |
| O=C(O)c1cc(NS(=O)(=O)c2ccccc2)cc2c(Nc3ccncn3)ncnc12 | 0.13 | 6.48 | 0.98 | 2.49 | 0.43 | 30 | 0.38 | CCC(=O)Nc1cc2c(Nc3ccc(NS(=O)(=O)c4ccccc4)cc3)ncnc2cc1OC | 6.10 |
| c1ccc(Nc2ncnnc2-c2ccnn2-c2ccccc2)cc1 | 0.12 | 6.45 | 1.06 | 2.36 | 0.62 | 24 | 0.31 | NC1CCN(Cc2ccn3ncnc(Nc4ccccc4)c23)CC1 | 8.05 |
| O=C(Nc1ncnc(Nc2cccc3ccccc23)c1O)c1cc2ccccc2cc1F | 0.12 | 6.47 | 0.97 | 2.36 | 0.35 | 32 | 0.31 | O=C(CCl)Nc1ccc2ncnc(Nc3cc(Cl)c(Cl)cc3F)c2c1 | 7.30 |
| c1ccc(Nc2nncnc2Nc2ccccc2Oc2cnncn2)cc1 | 0.11 | 6.50 | 1.04 | 2.75 | 0.54 | 27 | 0.29 | CCC(=O)Nc1cc2c(Nc3ccc(Oc4ccccc4)cc3)ncnc2cc1OC | 6.38 |
| Nc1ncnc2c(C(=O)Nc3ccc(Nc4ccccc4)c(Nc4ccccc4)c3)cccc12 | 0.11 | 6.74 | 1.11 | 2.24 | 0.26 | 34 | 0.36 | Nc1ncnc(Nc2ccc(OCc3ccccc3)c(Cl)c2)c1C(=O)Nc1ccccc1 | 6.11 |
| Nc1ncc(Cl)c(Nc2ncccc2C(=O)Nc2ccc(Cl)c(Cl)c2)n1 | 0.11 | 6.38 | 1.02 | 2.29 | 0.59 | 26 | 0.32 | NC(=O)Nc1ccc2ncnc(Nc3ccc(Oc4ccc(Cl)c(Cl)c4)c(Cl)c3)c2c1 | 6.15 |
| Oc1c(Cl)ncnc1Nc1ncnc2ccccc12 | 0.11 | 6.39 | 1.02 | 2.38 | 0.70 | 19 | 0.37 | Oc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.58 |
| CC(C)c1cccc(Nc2c(Nc3cc4ncncc4cn3)ncnc2Nc2ncccn2)c1 | 0.11 | 6.72 | 1.05 | 2.96 | 0.31 | 34 | 0.30 | C=CC(=O)Nc1cc2c(Nc3cccc(C)c3)ncnc2cn1 | 8.06 |
| Nc1ccc(Nc2cc3ncnn3c3ccccc23)cc1 | 0.11 | 6.35 | 0.98 | 2.27 | 0.55 | 21 | 0.30 | c1ccc(Oc2ccc(Nc3ccnc4ccccc34)cc2)cc1 | 6.13 |
| c1ccc(Nc2cncnc2Nc2cncnc2)cc1 | 0.11 | 6.39 | 1.03 | 2.36 | 0.75 | 20 | 0.29 | NC1CCN(Cc2ccn3ncnc(Nc4ccccc4)c23)CC1 | 8.05 |
| Nc1ncnc2cc(Nc3cncnc3)c(C(=O)O)c(Nc3cccc4ncncc34)c12 | 0.11 | 6.68 | 1.03 | 3.02 | 0.33 | 32 | 0.32 | Nc1ncnc(Nc2ccc(OCc3ccccc3)c(Cl)c2)c1C(=O)O | 6.11 |
