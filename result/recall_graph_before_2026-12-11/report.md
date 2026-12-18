# Graph generator: recall on several molecule sets

Atoms allowed: C, N, O, S, F, Cl; charges only in nitro / N-oxide groups; stereo removed. Up to 2000 molecules per set (seed 0); 'built' = a sequence of legal moves of the real generator gives the molecule. The whitelist is counted in the reference set `data/drugs/standardized.csv` (min_count 3): in-sample for that set, out-of-sample for the others.

| set | rows | in scope | tested | as configured | as configured, first atom carbon | permissive (weight 100-1500, no ring caps) | > 800 Da |
|---|---|---|---|---|---|---|---|
| drugs (reference, in-sample) | 9348 | 9348 (100%) | 2000 | 93.7% | 92.5% | 96.1% | 0.0% |
| AR ligands (ChEMBL) | 2594 | 2414 (93%) | 2000 | 98.7% | 97.6% | 98.8% | 0.1% |
| HER2 ligands (ChEMBL) | 2231 | 1937 (87%) | 1937 | 97.4% | 96.7% | 97.8% | 0.3% |
| DUD-E AR actives | 269 | 254 (94%) | 254 | 97.6% | 97.2% | 97.6% | 0.0% |
| DUD-E AR decoys (ZINC) | 14350 | 9697 (68%) | 2000 | 90.9% | 89.9% | 90.9% | 0.0% |
| DUD-E kinase decoys (ZINC) | 160850 | 119392 (74%) | 2000 | 83.5% | 83.4% | 83.5% | 0.0% |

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
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 8 (0.4%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 3 (0.1%) |
| aromatic atom without an aromatic ring that can be built as a unit | 3 (0.1%) |
| aromatic neighbour that no ring can fuse | 1 (0.1%) |

**AR ligands (ChEMBL)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 20 (1.0%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 3 (0.1%) |
| no non-aromatic atom to start from (every atom is aromatic: the generator starts from an atom, not a ring) | 2 (0.1%) |
| molecular weight above the maximum | 2 (0.1%) |

**HER2 ligands (ChEMBL)** (1937 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 18 (0.9%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 13 (0.7%) |
| molecular weight above the maximum | 6 (0.3%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 3 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 3 (0.2%) |
| aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system) | 2 (0.1%) |
| no non-aromatic atom to start from (every atom is aromatic: the generator starts from an atom, not a ring) | 2 (0.1%) |
| molecular weight below the minimum | 1 (0.1%) |

**DUD-E AR actives** (254 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 5 (2.0%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 1 (0.4%) |

**DUD-E AR decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 156 (7.8%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 7 (0.3%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 5 (0.2%) |
| aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system) | 3 (0.1%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 2 (0.1%) |
| no non-aromatic atom to start from (every atom is aromatic: the generator starts from an atom, not a ring) | 2 (0.1%) |
| fused ring tail ccc: not legal here (aromatic system not kekulizable, weight bound, ring caps or environments of the fusion atoms) | 1 (0.1%) |

**DUD-E kinase decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 280 (14.0%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 34 (1.7%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 7 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 6 (0.3%) |
| molecular weight below the minimum | 2 (0.1%) |
| aromatic atom without an aromatic ring that can be built as a unit | 1 (0.1%) |


## Why molecules are not built: as configured, first atom carbon

**drugs (reference, in-sample)** (2000 tested)

| reason | molecules |
|---|---|
| molecular weight below the minimum | 58 (2.9%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 37 (1.9%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 24 (1.2%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 8 (0.4%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 7 (0.3%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 5 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 4 (0.2%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 3 (0.1%) |

**AR ligands (ChEMBL)** (2000 tested)

| reason | molecules |
|---|---|
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 20 (1.0%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 20 (1.0%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 4 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 2 (0.1%) |
| molecular weight above the maximum | 2 (0.1%) |

**HER2 ligands (ChEMBL)** (1937 tested)

| reason | molecules |
|---|---|
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 18 (0.9%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 18 (0.9%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 12 (0.6%) |
| molecular weight above the maximum | 6 (0.3%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 3 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 2 (0.1%) |
| aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system) | 2 (0.1%) |
| molecular weight below the minimum | 1 (0.1%) |

**DUD-E AR actives** (254 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 5 (2.0%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 1 (0.4%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 1 (0.4%) |

**DUD-E AR decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 156 (7.8%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 22 (1.1%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 7 (0.3%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system) | 4 (0.2%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 4 (0.2%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 2 (0.1%) |
| fused ring tail ccc: not legal here (aromatic system not kekulizable, weight bound, ring caps or environments of the fusion atoms) | 1 (0.1%) |

**DUD-E kinase decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 280 (14.0%) |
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
| molecular weight below the minimum | 9 (0.5%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 8 (0.4%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic atom without an aromatic ring that can be built as a unit | 4 (0.2%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 3 (0.1%) |
| first atom O: a molecule cannot start from O here (its bare environment cannot be finished within the weight bounds) | 1 (0.1%) |

**AR ligands (ChEMBL)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 20 (1.0%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 3 (0.1%) |
| no non-aromatic atom to start from (every atom is aromatic: the generator starts from an atom, not a ring) | 2 (0.1%) |

**HER2 ligands (ChEMBL)** (1937 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 18 (0.9%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 13 (0.7%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 3 (0.2%) |
| aromatic atom without an aromatic ring that can be built as a unit | 3 (0.2%) |
| aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system) | 2 (0.1%) |
| no non-aromatic atom to start from (every atom is aromatic: the generator starts from an atom, not a ring) | 2 (0.1%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 1 (0.1%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 1 (0.1%) |

**DUD-E AR actives** (254 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 5 (2.0%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 1 (0.4%) |

**DUD-E AR decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 156 (7.8%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 7 (0.3%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 6 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 5 (0.2%) |
| aromatic atom shared by three rings or not a plain carbon / bridgehead nitrogen (peri-fused system) | 3 (0.1%) |
| aromatic ring atom outside the classes of the catalogue (N with 3 bonds, charge 1) | 2 (0.1%) |
| no non-aromatic atom to start from (every atom is aromatic: the generator starts from an atom, not a ring) | 2 (0.1%) |
| fused ring tail ccc: not legal here (aromatic system not kekulizable, weight bound, ring caps or environments of the fusion atoms) | 1 (0.1%) |

**DUD-E kinase decoys (ZINC)** (2000 tested)

| reason | molecules |
|---|---|
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 280 (14.0%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 34 (1.7%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 7 (0.3%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 6 (0.3%) |
| molecular weight below the minimum | 2 (0.1%) |
| aromatic atom without an aromatic ring that can be built as a unit | 1 (0.1%) |

