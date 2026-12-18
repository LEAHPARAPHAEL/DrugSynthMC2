| group | n | heavy atoms (median) | MW | GenScore | top-10 | best | Uni-Dock | SA | QED | arom rings | PAINS % | Brenk % | scaffolds/n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no-learning: search results | 47 | 18 | 249 | 22.8±0.6 | 28.9 | 32.1 | -9.17 | 1.44 | 0.76 | 2.28 | 2 | 19 | 0.53 |
| no-learning: all | 999 | 27 | 377 | 30.3±0.2 | 52.5 | 55.7 | -9.63 | 2.55 | 0.50 | 3.54 | 3 | 50 | 0.56 |
| graph random playouts | 994 | 20 | 300 | 22.4±0.3 | 49.5 | 57.1 | -7.69 | 2.93 | 0.59 | 1.88 | 3 | 50 | 0.64 |
| graph surrogate-guided | 1250 | 42 | 576 | 41.3±0.2 | 64.8 | 69.2 | -9.24 | 2.96 | 0.12 | 4.58 | 3 | 91 | 0.53 |
| known HER2 binders | 40 | 36 | 520 | 53.1±2.9 | 75.5 | 90.5 | -9.38 | 3.00 | 0.33 | 4.05 | 2 | 62 | 0.88 |
| decoys | 40 | 35 | 499 | 35.7±1.0 | 43.0 | 46.5 | -8.34 | 3.13 | 0.34 | 3.33 | 15 | 45 | 1.00 |

GenScore (higher better) by heavy atoms: mean (n)
| group | 0-14 | 15-17 | 18-20 | 21-24 | 25-29 | 30-34 | 35-39 | 40-98 |
|---|---|---|---|---|---|---|---|---|
| no-learning: search results | - | 20.8 (23) | 23.7 (20) | 30.3 (4) | - | - | - | - |
| no-learning: all | - | 20.9 (39) | 23.9 (101) | 27.7 (223) | 31.7 (333) | 34.0 (189) | 34.0 (107) | 37.4 (7) |
| graph random playouts | 13.6 (257) | 18.0 (148) | 22.1 (133) | 25.5 (144) | 28.8 (137) | 30.5 (93) | 33.7 (66) | 29.1 (16) |
| graph surrogate-guided | - | - | - | - | - | - | 38.8 (103) | 41.6 (1147) |
| known HER2 binders | - | - | - | - | 60.7 (3) | 45.1 (10) | 48.8 (13) | 61.1 (14) |
| decoys | - | - | - | - | 32.0 (3) | 34.6 (14) | 36.9 (22) | 37.4 (1) |

Uni-Dock kcal/mol (lower better) by heavy atoms: mean (n)
| group | 0-14 | 15-17 | 18-20 | 21-24 | 25-29 | 30-34 | 35-39 | 40-98 |
|---|---|---|---|---|---|---|---|---|
| no-learning: search results | - | -8.8 (23) | -9.3 (20) | -10.7 (4) | - | - | - | - |
| no-learning: all | - | -8.7 (39) | -9.3 (101) | -9.7 (223) | -9.9 (333) | -9.7 (189) | -9.0 (107) | -10.2 (7) |
| graph random playouts | -6.6 (257) | -7.6 (148) | -8.2 (133) | -8.4 (144) | -8.6 (137) | -8.0 (93) | -7.6 (66) | -6.2 (16) |
| graph surrogate-guided | - | - | - | - | - | - | -9.6 (103) | -9.2 (1147) |
| known HER2 binders | - | - | - | - | -11.2 (3) | -9.7 (10) | -9.9 (13) | -8.3 (14) |
| decoys | - | - | - | - | -9.7 (3) | -8.5 (14) | -7.9 (22) | -10.1 (1) |

SA (lower easier) by heavy atoms: mean (n)
| group | 0-14 | 15-17 | 18-20 | 21-24 | 25-29 | 30-34 | 35-39 | 40-98 |
|---|---|---|---|---|---|---|---|---|
| no-learning: search results | - | 1.4 (23) | 1.5 (20) | 1.5 (4) | - | - | - | - |
| no-learning: all | - | 1.5 (39) | 2.0 (101) | 2.4 (223) | 2.6 (333) | 2.8 (189) | 3.1 (107) | 3.0 (7) |
| graph random playouts | 2.4 (257) | 2.6 (148) | 2.8 (133) | 3.0 (144) | 3.3 (137) | 3.7 (93) | 4.0 (66) | 3.9 (16) |
| graph surrogate-guided | - | - | - | - | - | - | 2.9 (103) | 3.0 (1147) |
| known HER2 binders | - | - | - | - | 2.4 (3) | 2.9 (10) | 3.0 (13) | 3.1 (14) |
| decoys | - | - | - | - | 2.9 (3) | 2.9 (14) | 3.3 (22) | 2.5 (1) |

best 10 no-learning molecules by GenScore
55.7 -12.5 SA 2.5 ha 35 CN(C(=O)Oc1ccccc1Oc1cccc(-c2ccnc(-c3cnc[nH]3)c2)c1)c1ccccc1
54.9 -9.3 SA 3.3 ha 33 COc1cccc(-c2cc(S(=O)(=O)c3c4c(c(Cl)cn4C)c4nc[nH]c(=O)n34)c(Cl)cn2)c1
54.7 -9.6 SA 2.8 ha 36 Cc1cc2c(CC=O)c(CSc3ccccc3CCCOc3ccccc3)cnc2c2cnccc12
54.3 -11.1 SA 2.9 ha 29 Cc1cccc(-c2cc(-c3ccnc([N+](=O)[O-])n3)cc3c(=O)[nH]c(=O)[nH]c23)c1C
52.9 -10.2 SA 3.1 ha 40 C=CCNc1ccccc1Oc1ccccc1Nc1cccc(-c2nccc3c(=O)[nH]cnc23)c1CC(=O)CO
51.5 -9.3 SA 4.2 ha 36 CCN(CC)C(=O)C(C=Cc1cnc2ccccn12)NCC1=C(F)CCc2c1noc2NS(C)(=O)=O
50.8 -11.5 SA 2.3 ha 33 O=C(Oc1cccc(S(=O)(=O)Nc2ncnc(Nc3ccccc3O)n2)c1)c1ccccc1
50.7 -11.4 SA 3.1 ha 38 Cc1cc(S(=O)(=O)O[N+](=O)c2nc(-c3ccccc3)c(-c3cccc(Cc4ccccc4)c3)o2)ccc1S
50.2 -11.8 SA 2.4 ha 33 Nc1nc(-c2ccccc2)cc(-c2ccccc2Nc2cc(-c3ncccn3)ccc2O)n1
49.8 -8.2 SA 3.5 ha 38 Nc1ccc(N(C(CCl)CS(=O)(=O)c2cc(-c3ccccc3)ncc2Cl)S(=O)(=O)c2ccccc2)c(O)c1

10 random search results
21.7 SA 1.5 ha 18 Cc1ccc(NS(=O)(=O)c2ccccc2)c(C)c1
20.3 SA 1.4 ha 17 Cc1ccc(NS(=O)(=O)c2ccccc2)cc1
22.5 SA 1.3 ha 17 O=C(NCc1ccccc1)c1ccc(O)cc1
17.8 SA 1.4 ha 17 Cc1ccc(S(=O)(=O)Nc2ccccc2)cc1
22.1 SA 1.7 ha 20 CCN(c1ccc(C)cc1)S(=O)(=O)c1ccc(Cl)cc1
23.4 SA 1.5 ha 18 COc1cccc(S(=O)(=O)Nc2ccccc2)c1
18.4 SA 1.5 ha 17 Cc1ccccc1S(=O)(=O)Nc1ccccc1
20.8 SA 1.2 ha 17 COc1ccccc1C(=O)Nc1ccccc1
20.9 SA 1.7 ha 18 COc1cccc(-c2ccccc2S(N)(=O)=O)c1
25.0 SA 1.3 ha 18 Cc1ccc(CNC(=O)c2ccc(F)cc2)cc1

molecules above the median known binder (GenScore 54.7)
no-learning: search results: 0 of 47 (0.0 %)
no-learning: all: 3 of 999 (0.3 %)
graph random playouts: 1 of 994 (0.1 %)
graph surrogate-guided: 31 of 1250 (2.5 %)
known HER2 binders: 20 of 40 (50.0 %)
decoys: 0 of 40 (0.0 %)
