# GNRPA guided by a forest fitted on HER2 ligands

Training: 2231 ChEMBL HER2 ligands; scaffold CV {'n': 2231, 'scaffolds': 913, 'spearman': 0.8031477194487586, 'spearman_heavy_atoms': 0.431436041183497, 'rmse': 0.7145117480406169, 'auroc_potent_ge7': 0.8891292577516944, 'pred_sd': 0.8511468192667456, 'label_sd': 1.1855934632140055}

Searches: {'searches': 96, 'searches_failed': 0, 'pool_restarts': 0, 'search_seconds_mean': 5.658044586579005, 'search_seconds_max': 12.107869148254395, 'searches_cut': 0, 'wall_seconds': 70.38718175888062}

Mean diversity inside one search 0.688; between the 96 searches' own results 0.771 (share of result pairs with Tanimoto >= 0.5: 0.013)

| index | GNRPA + forest (all harvested) | GNRPA + forest (searches' results) | prior playouts (no learning) | known ligands pChEMBL >= 7 (in-sample for the forest) | docking campaign run B, top 400 by label |
|---|---|---|---|---|---|
| n | 884.000 | 95.000 | 800.000 | 1059.000 | 400.000 |
| heavy_atoms_median | 20.000 | 22.000 | 20.000 | 36.000 | 31.000 |
| rf_pred_median | 5.988 | 6.194 | 5.400 | 7.604 | 5.802 |
| rf_pred_p90 | 6.297 | 6.432 | 5.848 | 8.263 | 6.245 |
| rf_pred_ge7 | 0.000 | 0.000 | 0.000 | 0.902 | 0.000 |
| rf_std_median | 1.080 | 1.066 | 0.976 | 0.409 | 1.075 |
| sa_median | 2.087 | 2.049 | 2.791 | 2.932 | 2.468 |
| qed_median | 0.706 | 0.698 | 0.622 | 0.327 | 0.395 |
| reward_median | 0.529 | 0.609 | 0.243 | 0.372 | 0.368 |
| internal_diversity | 0.789 | 0.772 | 0.885 | 0.773 | 0.839 |
| scaffolds_per_molecule | 0.695 | 0.853 | 0.668 | 0.515 | 0.998 |
| top_scaffold_share | 0.032 | 0.084 | 0.190 | 0.045 | 0.005 |
| nn_potent_median | 0.273 | 0.290 | 0.200 | 1.000 | 0.236 |
| nn_potent_ge0.4 | 0.019 | 0.063 | 0.004 | 1.000 | 0.005 |
| nn_potent_ge0.6 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| nn_all_median | 0.299 | 0.328 | 0.233 | 1.000 | 0.261 |
| novel_vs_all_lt0.4 | 0.937 | 0.874 | 0.988 | 0.000 | 0.978 |
| grp:4-anilinoquinazoline | 0.007 | 0.042 | 0.000 | 0.427 | 0.007 |
| grp:4-anilinoquinoline(-3-carbonitrile) | 0.008 | 0.011 | 0.000 | 0.013 | 0.005 |
| grp:fused pyrimidine (any, aromatic) | 0.002 | 0.000 | 0.004 | 0.295 | 0.007 |
| grp:pyrrolo/thieno-pyrimidine | 0.001 | 0.000 | 0.000 | 0.059 | 0.000 |
| grp:pyrrolotriazine | 0.000 | 0.000 | 0.000 | 0.045 | 0.003 |
| grp:aminopyrimidine | 0.169 | 0.126 | 0.034 | 0.020 | 0.090 |
| grp:aryl-NH-aryl | 0.747 | 0.768 | 0.060 | 0.770 | 0.325 |
| grp:3-Cl-4-F-aniline | 0.001 | 0.011 | 0.000 | 0.080 | 0.000 |
| grp:halo-aryl | 0.235 | 0.211 | 0.312 | 0.650 | 0.345 |
| grp:pyridine | 0.380 | 0.347 | 0.236 | 0.212 | 0.573 |
| grp:triazine | 0.109 | 0.137 | 0.019 | 0.000 | 0.052 |
| grp:nitrile | 0.002 | 0.000 | 0.021 | 0.025 | 0.005 |
| grp:acrylamide | 0.002 | 0.011 | 0.009 | 0.357 | 0.000 |
| grp:amide | 0.193 | 0.211 | 0.231 | 0.650 | 0.147 |
| grp:urea | 0.020 | 0.011 | 0.021 | 0.018 | 0.010 |
| grp:sulfonamide | 0.058 | 0.074 | 0.106 | 0.013 | 0.163 |
| grp:ester | 0.041 | 0.032 | 0.106 | 0.014 | 0.070 |
| grp:nitro | 0.006 | 0.000 | 0.091 | 0.001 | 0.022 |
| grp:carboxylic acid | 0.027 | 0.000 | 0.071 | 0.003 | 0.015 |
| grp:alkyne | 0.000 | 0.000 | 0.006 | 0.101 | 0.005 |
| grp:basic amine | 0.015 | 0.000 | 0.220 | 0.522 | 0.018 |
| rings_mean | 2.853 | 2.947 | 2.210 | 4.782 | 4.532 |
| aromatic_rings_mean | 2.845 | 2.937 | 1.949 | 3.909 | 4.508 |

## Best 20

| smiles | reward | rf_pchembl | rf_std | sa | qed | heavy | nn_similarity | nn_smiles | nn_pchembl |
|---|---|---|---|---|---|---|---|---|---|
| Cc1ccc(Nc2ncnc(N)c2N)cc1 | 0.81 | 6.67 | 0.90 | 2.01 | 0.71 | 16 | 0.38 | Cc1ccc(Nc2ncnn3ccc(CN4CCC(N)CC4)c23)cc1 | 8.22 |
| c1ccc2ncc(Nc3ncnc4ccccc34)cc2c1 | 0.79 | 6.59 | 0.84 | 1.92 | 0.60 | 21 | 0.46 | Cn1cc(-c2ccc3ncnc(Nc4ccc5ncccc5c4)c3c2)cn1 | 6.06 |
| Oc1cccc(Nc2ncnc3ccccc23)c1 | 0.79 | 6.58 | 0.85 | 1.84 | 0.72 | 18 | 0.50 | Oc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.58 |
| c1ccc(Nc2ncnc3ccccc23)cc1 | 0.75 | 6.48 | 0.87 | 1.59 | 0.72 | 17 | 0.48 | Oc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.58 |
| Nc1ncnc(Nc2ccccc2)c1N | 0.75 | 6.48 | 0.93 | 1.97 | 0.68 | 15 | 0.38 | CO/N=C/c1c(N)ncnc1Nc1cccc(Br)c1 | 6.25 |
| c1ccc(Nc2cncnc2Nc2cccc3ccccc23)cc1 | 0.73 | 6.48 | 1.02 | 2.02 | 0.55 | 24 | 0.33 | c1ccc(Oc2ccc(Nc3ccnc4ccccc34)cc2)cc1 | 6.13 |
| COc1ccc(Nc2nccnc2Nc2ccccc2)cc1 | 0.73 | 6.43 | 0.96 | 1.94 | 0.74 | 22 | 0.45 | COc1ccc2ncnc(Nc3ccc(OCc4ccccc4)cc3)c2c1 | 6.51 |
| Cc1ccc(Nc2ncncc2N)cc1 | 0.73 | 6.44 | 1.06 | 2.00 | 0.78 | 15 | 0.35 | Cc1ccc(Nc2ncnn3ccc(CN4CCC(N)CC4)c23)cc1 | 8.22 |
| Cc1c(N)ncnc1Nc1ccccc1 | 0.72 | 6.39 | 0.96 | 1.99 | 0.78 | 15 | 0.39 | CO/N=C/c1c(N)ncnc1Nc1cccc(Br)c1 | 6.25 |
| CCNc1c(Nc2ccccc2)ncnc1C(=O)c1ccccc1 | 0.72 | 6.56 | 0.98 | 2.18 | 0.68 | 24 | 0.33 | CCC(=O)Nc1cc2c(Nc3ccc(Oc4ccccc4)cc3)ncnc2cc1OC | 6.38 |
| c1ccc(Nc2ccc(Nc3ncnc(Nc4ccccc4)n3)cc2)cc1 | 0.72 | 6.38 | 0.94 | 1.82 | 0.45 | 27 | 0.32 | CN1CCN(c2ccc(Nc3ncc4nc(Nc5ccccc5)n(C5CCCC5)c4n3)cc2)CC1 | 7.22 |
| c1ccc(CNc2cnc(Nc3ccccc3)nc2Nc2ccccc2)cc1 | 0.70 | 6.38 | 1.07 | 2.00 | 0.40 | 28 | 0.29 | CC1(C)C(=O)N([C@H]2CCc3c(O)cccc32)c2nc(Nc3ccccc3)ncc21 | 5.00 |
| Cc1cccc(Nc2ncnc(Nc3ccccc3)n2)c1 | 0.70 | 6.38 | 1.10 | 1.89 | 0.76 | 21 | 0.38 | C=CC(=O)Nc1ccc2ncnc(Nc3cccc(C)c3)c2c1 | 8.66 |
| O=C(Nc1ccc2ccccc2c1)c1cnc(-c2ccncc2)s1 | 0.70 | 6.41 | 1.06 | 2.06 | 0.60 | 24 | 0.35 | CNC(=O)c1cc(Nc2ccc(-c3nc4ccccc4s3)cc2)ccn1 | 5.96 |
| O=C(Nc1cccc(NC(=O)c2ncccn2)c1)c1ccccc1 | 0.70 | 6.38 | 1.11 | 1.82 | 0.77 | 24 | 0.44 | O=C(Nc1cccc(NC(=O)c2ccccn2)c1)NC1CCCCC1 | 7.19 |
| Nc1cncnc1Nc1ccc(F)c(Cl)c1 | 0.70 | 6.49 | 0.85 | 2.20 | 0.84 | 16 | 0.51 | CO/N=C/c1c(N)ncnc1Nc1ccc(F)c(Cl)c1 | 6.69 |
| Nc1ncnc(Nc2ccc(-c3nnnn3-c3ccccc3Cl)cc2)c1N | 0.70 | 6.74 | 1.00 | 2.40 | 0.49 | 27 | 0.34 | N#Cc1c(N)ncnc1Nc1ccc(OCc2ccccc2)c(Cl)c1 | 6.33 |
| O=C(Nc1ncncc1C(=O)Nc1ccc(Oc2ccccc2)cc1)c1ccncn1 | 0.69 | 6.58 | 0.95 | 2.28 | 0.50 | 31 | 0.37 | C=CC(=O)Nc1ccc2ncnc(Nc3ccc(Oc4ccccc4)cc3)c2c1 | 8.07 |
| CNc1ccccc1C(=O)Nc1cccc(NC(=O)c2cncnc2)c1 | 0.69 | 6.37 | 1.15 | 2.00 | 0.66 | 26 | 0.33 | O=C(Nc1cccc(NC(=O)c2ccccn2)c1)NC1CCCCC1 | 7.19 |
| Clc1nnc(Nc2ccc(-c3ccccc3)cc2)nc1Nc1ccccc1 | 0.69 | 6.37 | 1.08 | 2.04 | 0.47 | 27 | 0.27 | c1ccc2sc(-c3ccc(Nc4ncnc5[nH]ccc45)cc3)nc2c1 | 5.51 |
