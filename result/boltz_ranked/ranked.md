# Molecules ranked by Boltz-2 binder probability (HER2 / 3PP0)

All top-10 checks so far (9 runs, 96 distinct molecules, 91 with a Boltz-2 label). Full table: `ranked.csv` (columns: rank, probabilities, AiZynthFinder, run, config, round, how the top was selected, size, SA, QED, SMILES). Binders 0.54, decoys 0.10 on the HER2 benchmark.

| rank | Boltz-2 prob | pIC50 | AiZynthFinder std / strict | run (config `configs/<run>.yml`) | round | heavy atoms | SA | QED | SMILES |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.63 | 6.44 | no / yes | `campaign_gnrpa_consensus` | 15 | 27 | 2.30 | 0.55 | `c1ccc(Nc2nc(CNc3cccnc3)nc(-c3ccncc3)n2)cc1` |
| 2 | 0.59 | 5.75 | yes / yes | `campaign_sample_gnrpa` | 15 | 26 | 2.20 | 0.49 | `c1ccc(-c2cccc(Nc3cc4nncn4c4ccccc34)c2)cc1` |
| 3 | 0.57 | 6.67 | no / no | `campaign_sample_net4` | 10 | 26 | 2.49 | 0.62 | `NC(=O)c1nc(-c2ccc(Oc3ccccc3)c(Cl)c2)c(Cl)c(N)c1N` |
| 4 | 0.56 | 6.30 | no / yes | `campaign_gnrpa_consensus` | 15 | 27 | 2.32 | 0.55 | `c1ccc(Nc2nc(CNc3ccncc3)nc(-c3ccncc3)n2)cc1` |
| 5 | 0.53 | 5.89 | yes / yes | `campaign_sample_gnrpa` | 15 | 30 | 2.26 | 0.48 | `CC(=O)Nc1nc(Nc2ccccc2)cc(-c2cncc(-c3cccc(C)c3)c2)n1` |
| 6 | 0.52 | 5.86 | no / yes | `campaign_alphazero_single_1000` | 6 | 30 | 2.55 | 0.35 | `O=c1ccoc2c(Nc3cc(-c4ccccc4)c(F)cc3F)cc3ccccc3c12` |
| 7 | 0.51 | 7.27 | no / yes | `campaign_gnrpa_night2` | 30 | 43 | 2.54 | 0.18 | `O=C(Oc1ccccc1OC(=O)c1cccc(OC(=O)c2cccnc2)c1OC(=O)c1ccccc1)c1cccc(O)c1` |
| 8 | 0.47 | 5.09 | no / no | `campaign_gnrpa_night2` | 1 | 44 | 2.65 | 0.14 | `O=C(Oc1ccccc1)c1cccc(Oc2c(C(=O)Oc3ccccc3)cc(C(=O)Oc3ccccc3)c3cncnc23)c1` |
| 9 | 0.46 | 5.94 | no / no | `campaign_sample_net4` | 34 | 27 | 2.73 | 0.60 | `Cc1cccc(-c2cc(F)cc(-c3c(N)ncnc3-c3ccccn3)n2)n1` |
| 10 | 0.40 | 5.83 | no / no | `campaign_sample_nmcs` | 8 | 32 | 2.64 | 0.48 | `COc1cccc(C=Cc2nnc(-c3ccnc(Nc4ccc5c(c4)OCCO5)n3)o2)c1` |
