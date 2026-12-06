# Graph generator: reachability of reference molecules

Reference `data/drugs/standardized.csv` (9348 molecules), sample 800, seed 0, min_count 3. 'built' = the real generator reproduces the molecule (checked by InChIKey) with legal moves only. Caps of the data: {'max_rings': 10, 'max_ring_system': 10, 'min_ring_size': 3, 'max_ring_size': 24}.

| variant | built | seconds |
|---|---|---|
| as configured | 91.5% | 29.4 |
| min weight 100 | 93.9% | 30.0 |
| min weight 100, no ring caps | 93.9% | 29.8 |

## Why molecules are not built: as configured

| reason | molecules |
|---|---|
| molecular weight below the minimum | 24 (3.0%) |
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 18 (2.2%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 10 (1.2%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 9 (1.1%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 3 (0.4%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 2 (0.2%) |
| aromatic neighbour that no ring can fuse | 1 (0.1%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 1 (0.1%) |

## Why molecules are not built: min weight 100

| reason | molecules |
|---|---|
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 18 (2.2%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 11 (1.4%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 9 (1.1%) |
| molecular weight below the minimum | 4 (0.5%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 3 (0.4%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 2 (0.2%) |
| aromatic neighbour that no ring can fuse | 1 (0.1%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 1 (0.1%) |

## Why molecules are not built: min weight 100, no ring caps

| reason | molecules |
|---|---|
| aromatic atom shared by three rings or not a plain carbon (peri-fused system) | 18 (2.2%) |
| no aliphatic carbon to start from (the first atom of the generator is a carbon) | 11 (1.4%) |
| atom environment not in the whitelist (rare atom neighbourhood: fewer than min_count molecules) | 9 (1.1%) |
| molecular weight below the minimum | 4 (0.5%) |
| fused aromatic ring tail not in the catalogue (fewer than min_count molecules) | 3 (0.4%) |
| aromatic ring that is not in the unit catalogue (fewer than min_count molecules) | 2 (0.2%) |
| aromatic neighbour that no ring can fuse | 1 (0.1%) |
| aromatic ring atom outside the classes of the catalogue (C with 3 bonds, charge 0) | 1 (0.1%) |
