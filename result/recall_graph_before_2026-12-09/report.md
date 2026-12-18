# Graph generator: recall on several molecule sets

Atoms allowed: C, N, O, S, F, Cl; charges only in nitro / N-oxide groups; stereo removed. Up to 2000 molecules per set (seed 0); 'built' = a sequence of legal moves of the real generator gives the molecule. The whitelist is counted in the reference set `data/drugs/standardized.csv` (min_count 3): in-sample for that set, out-of-sample for the others.

| set | rows | in scope | tested | as configured | permissive (weight 100-1500, no ring caps) | > 800 Da |
|---|---|---|---|---|---|---|
| drugs (reference, in-sample) | 9348 | 9348 (100%) | 2000 | 90.7% | 93.0% | 0.0% |
| AR ligands (ChEMBL) | 2594 | 2414 (93%) | 2000 | 97.1% | 97.2% | 0.1% |
| HER2 ligands (ChEMBL) | 2231 | 1937 (87%) | 1937 | 86.2% | 86.5% | 0.3% |
| DUD-E AR actives | 269 | 254 (94%) | 254 | 96.5% | 96.5% | 0.0% |
| DUD-E AR decoys (ZINC) | 14350 | 9697 (68%) | 2000 | 84.5% | 84.5% | 0.0% |
| DUD-E kinase decoys (ZINC) | 160850 | 119392 (74%) | 2000 | 80.9% | 80.9% | 0.0% |

'in scope' = molecules left after the restriction to the allowed atoms / charges and removal of duplicates; '> 800 Da' = share of the tested molecules heavier than the default maximum weight.

## Removed by the restriction

- drugs (reference, in-sample): none
- AR ligands (ChEMBL): element:Br 122, charged 36, element:I 16, element:Si 5, element:P 1
- HER2 ligands (ChEMBL): element:Br 264, element:I 19, element:P 11
- DUD-E AR actives: element:I 8, element:Br 7
- DUD-E AR decoys (ZINC): element:Br 3504, element:I 625, duplicate 294, charged 138, element:H 58, element:P 34
- DUD-E kinase decoys (ZINC): duplicate 25782, element:Br 13757, element:I 824, element:P 504, element:H 392, charged 198, unparsable 1

## Why molecules are not built: as configured

**drugs (reference, in-sample)** (2000 tested)

| reason | molecules |
|---|---|
| molecular weight below the minimum | 58 (2.9%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 37 (1.9%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 36 (1.8%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 24 (1.2%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 7 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 7 (0.3%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 5 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 4 (0.2%) |

**AR ligands (ChEMBL)** (2000 tested)

| reason | molecules |
|---|---|
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 20 (1.0%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 20 (1.0%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 10 (0.5%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 4 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 2 (0.1%) |
| molecular weight above the maximum | 2 (0.1%) |

**HER2 ligands (ChEMBL)** (1937 tested)

| reason | molecules |
|---|---|
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 218 (11.3%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 18 (0.9%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 18 (0.9%) |
| molecular weight above the maximum | 6 (0.3%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 3 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 2 (0.1%) |
| molecular weight below the minimum | 1 (0.1%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 1 (0.1%) |

**DUD-E AR actives** (254 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 5 (2.0%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 2 (0.8%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 1 (0.4%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 1 (0.4%) |

**DUD-E AR decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 156 (7.8%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 114 (5.7%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 22 (1.1%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 7 (0.3%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 4 (0.2%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 2 (0.1%) |

**DUD-E kinase decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 280 (14.0%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 49 (2.5%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 34 (1.7%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 7 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 6 (0.3%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 3 (0.1%) |
| molecular weight below the minimum | 2 (0.1%) |
| aromatic atom without an aromatic ring that can be built as a unit | 1 (0.1%) |


## Why molecules are not built: permissive (weight 100-1500, no ring caps)

**drugs (reference, in-sample)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 38 (1.9%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 36 (1.8%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 30 (1.5%) |
| molecular weight below the minimum | 9 (0.5%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 7 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 7 (0.3%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 5 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 4 (0.2%) |

**AR ligands (ChEMBL)** (2000 tested)

| reason | molecules |
|---|---|
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 20 (1.0%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 20 (1.0%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 10 (0.5%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 4 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 2 (0.1%) |

**HER2 ligands (ChEMBL)** (1937 tested)

| reason | molecules |
|---|---|
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 220 (11.4%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 18 (0.9%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 18 (0.9%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 3 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 2 (0.1%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 1 (0.1%) |

**DUD-E AR actives** (254 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 5 (2.0%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 2 (0.8%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 1 (0.4%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 1 (0.4%) |

**DUD-E AR decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 156 (7.8%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 114 (5.7%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 22 (1.1%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 7 (0.3%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 4 (0.2%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 2 (0.1%) |

**DUD-E kinase decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 280 (14.0%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 49 (2.5%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 34 (1.7%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 7 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 6 (0.3%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 3 (0.1%) |
| molecular weight below the minimum | 2 (0.1%) |
| aromatic atom without an aromatic ring that can be built as a unit | 1 (0.1%) |

