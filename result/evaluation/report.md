# Generator evaluation

Generator config `configs/default.yml`; reference `data/drugs/standardized.csv` (9348 molecules). Seed 0.

## 1. Reachability of reference molecules

800 reference molecules, n-gram pruning off, search budget 100000 nodes per molecule. 'built' = a legal move sequence gives exactly the molecule; 'terminal' = ... and the sequence ends in a terminal state (a playout can end there). 'undecided' = the budget ran out, so 'built' is a lower bound.

| variant | built | built, terminal | undecided | search exhausted | static reason |
|---|---|---|---|---|---|
| rules as configured | 51.5% | 39.0% | 36.8% | 0.0% | 11.8% |
| + token budget 200 | 58.2% | 41.9% | 30.0% | 0.0% | 11.8% |
| + 4 open rings | 61.4% | 42.8% | 26.9% | 0.0% | 11.8% |
| + ring sizes 3-8 | 69.6% | 46.9% | 26.4% | 0.0% | 4.0% |

Why molecules are not built with the rules as configured (a molecule can have several static reasons):

| reason | molecules |
|---|---|
| search-limit | 294 (36.8%) |
| ring smaller than the minimum size | 63 (7.9%) |
| charged atom (the vocabulary has no charges) | 20 (2.5%) |
| bond O-S order 1 not in the bond table | 8 (1.0%) |
| bond S-S order 1 not in the bond table | 2 (0.2%) |
| bond O-O order 1 not in the bond table | 1 (0.1%) |
| bond N-S order 2 not in the bond table | 1 (0.1%) |

## 2. Generated molecules, heuristic weight 1.0

2000 playouts: 100.0% valid, 98.6% unique, 82.6% ended through the token budget (so their size is decided by the budget, not by chemistry), mean 60.2 tokens.

| property | reference mean | generated mean | KS distance | reference p10/p50/p90 | generated p10/p50/p90 |
|---|---|---|---|---|---|
| heavy atoms | 25.76 | 31.65 | 0.526 | 15.00/25.00/37.00 | 16.00/34.00/39.00 |
| molecular weight | 364.21 | 457.32 | 0.537 | 210.25/355.49/527.66 | 245.23/486.50/565.87 |
| logP | 2.94 | 2.97 | 0.087 | 0.40/3.03/5.36 | -0.04/2.86/6.03 |
| H-bond donors | 1.68 | 3.15 | 0.407 | 0.00/1.00/3.00 | 1.00/3.00/5.00 |
| H-bond acceptors | 4.66 | 6.44 | 0.355 | 2.00/4.00/8.00 | 3.00/7.00/10.00 |
| polar surface area | 77.37 | 105.96 | 0.305 | 29.02/72.84/127.78 | 44.62/106.56/165.27 |
| rotatable bonds | 5.33 | 10.54 | 0.532 | 1.00/5.00/10.00 | 3.00/11.00/17.00 |
| rings | 3.05 | 2.16 | 0.238 | 1.00/3.00/5.00 | 0.00/2.00/4.00 |
| aromatic rings | 1.85 | 0.15 | 0.702 | 0.00/2.00/3.00 | 0.00/0.00/1.00 |
| fraction sp3 carbon | 0.42 | 0.49 | 0.221 | 0.13/0.40/0.75 | 0.27/0.50/0.70 |
| fraction of atoms in rings | 0.59 | 0.34 | 0.541 | 0.33/0.62/0.82 | 0.00/0.35/0.58 |
| O:C ratio | 0.19 | 0.19 | 0.058 | 0.04/0.15/0.36 | 0.04/0.16/0.35 |
| N:C ratio | 0.15 | 0.18 | 0.158 | 0.00/0.12/0.31 | 0.04/0.16/0.32 |
| spiro atoms present | 3.2% | 0.2% | 0.030 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| bridgehead atoms present | 5.0% | 1.1% | 0.040 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| has 3-ring | 4.7% | 0.0% | 0.047 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| has 4-ring | 3.7% | 0.0% | 0.037 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| has 5-ring | 51.3% | 48.9% | 0.023 | 0.00/1.00/1.00 | 0.00/0.00/1.00 |
| has 6-ring | 91.0% | 69.7% | 0.213 | 1.00/1.00/1.00 | 0.00/1.00/1.00 |
| has 7-ring | 5.2% | 30.8% | 0.256 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| has 8-ring | 0.3% | 0.0% | 0.003 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| has ring of 9+ | 1.2% | 0.0% | 0.012 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: amide | 36.6% | 53.2% | 0.166 | 0.00/0.00/1.00 | 0.00/1.00/1.00 |
| group: sulfonamide | 6.3% | 6.4% | 0.001 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: sulfone | 1.8% | 4.8% | 0.029 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: sulfoxide | 0.5% | 3.8% | 0.033 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: carboxylic acid | 15.6% | 10.2% | 0.054 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: ester | 13.9% | 10.2% | 0.036 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: ketone | 11.4% | 35.0% | 0.236 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: aldehyde | 0.8% | 12.8% | 0.120 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: nitrile | 3.6% | 3.2% | 0.004 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: alkyne | 1.8% | 4.6% | 0.028 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: CF3 | 6.0% | 12.4% | 0.064 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: aryl halide | 23.7% | 1.4% | 0.223 | 0.00/0.00/1.00 | 0.00/0.00/0.00 |
| group: alkyl halide | 10.3% | 36.1% | 0.258 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: ether | 49.2% | 57.5% | 0.083 | 0.00/0.00/1.00 | 0.00/1.00/1.00 |
| group: hydroxyl | 43.1% | 53.6% | 0.105 | 0.00/0.00/1.00 | 0.00/1.00/1.00 |
| group: primary amine | 16.5% | 25.5% | 0.090 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: secondary amine | 38.8% | 76.2% | 0.374 | 0.00/0.00/1.00 | 0.00/1.00/1.00 |
| group: tertiary amine | 41.5% | 24.9% | 0.166 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: thioether | 7.5% | 18.0% | 0.105 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: thiol | 0.5% | 2.2% | 0.018 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: N-N bond | 2.9% | 18.8% | 0.158 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: N-O bond | 5.3% | 8.8% | 0.036 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: S-S or O-O bond | 0.4% | 0.0% | 0.004 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: cumulene | 0.0% | 0.1% | 0.001 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: aromatic ring | 84.1% | 14.3% | 0.697 | 0.00/1.00/1.00 | 0.00/0.00/1.00 |

Molecules with an atom neighbourhood that fewer than 3 reference molecules have: **41.1%** (reference itself, leave-one-out: 1.3%). Most frequent: `S[H0](-C,-N)` x167; `C[H0](~C,~C,=C)` x76; `C[H0](-F,-F,=C)` x73; `S[H0](-N,-N)` x65; `C[H0](-N,-O,=C)` x60; `S[H0](-C,-N,=O)` x38; `C[H2](=N)` x37; `N[H1](-N,-S)` x33.

Novelty (highest Tanimoto similarity, Morgan radius 2, to the reference):

| | mean | median | share >= 0.9 | share >= 0.7 | share < 0.4 |
|---|---|---|---|---|---|
| generated | 0.21 | 0.19 | 0.1% | 0.2% | 98.2% |
| reference, leave-one-out | 0.55 | 0.55 | 1.5% | 24.3% | 25.0% |

## 2. Generated molecules, heuristic weight 0.0

2000 playouts: 100.0% valid, 76.3% unique, 26.6% ended through the token budget (so their size is decided by the budget, not by chemistry), mean 31.3 tokens.

| property | reference mean | generated mean | KS distance | reference p10/p50/p90 | generated p10/p50/p90 |
|---|---|---|---|---|---|
| heavy atoms | 25.76 | 20.49 | 0.370 | 15.00/25.00/37.00 | 3.00/16.00/43.00 |
| molecular weight | 364.21 | 346.59 | 0.326 | 210.25/355.49/527.66 | 41.05/278.31/725.98 |
| logP | 2.94 | 0.62 | 0.555 | 0.40/3.03/5.36 | -1.18/0.60/2.50 |
| H-bond donors | 1.68 | 2.42 | 0.207 | 0.00/1.00/3.00 | 0.00/2.00/6.00 |
| H-bond acceptors | 4.66 | 8.45 | 0.365 | 2.00/4.00/8.00 | 1.00/7.00/18.00 |
| polar surface area | 77.37 | 99.15 | 0.255 | 29.02/72.84/127.78 | 12.03/75.25/221.75 |
| rotatable bonds | 5.33 | 7.39 | 0.239 | 1.00/5.00/10.00 | 0.00/6.00/18.00 |
| rings | 3.05 | 1.10 | 0.510 | 1.00/3.00/5.00 | 0.00/1.00/3.00 |
| aromatic rings | 1.85 | 0.03 | 0.814 | 0.00/2.00/3.00 | 0.00/0.00/0.00 |
| fraction sp3 carbon | 0.42 | 0.62 | 0.411 | 0.13/0.40/0.75 | 0.00/0.67/1.00 |
| fraction of atoms in rings | 0.59 | 0.20 | 0.638 | 0.33/0.62/0.82 | 0.00/0.13/0.53 |
| O:C ratio | 0.19 | 0.38 | 0.374 | 0.04/0.15/0.36 | 0.00/0.31/1.00 |
| N:C ratio | 0.15 | 0.55 | 0.628 | 0.00/0.12/0.31 | 0.00/0.50/1.00 |
| spiro atoms present | 3.2% | 0.4% | 0.029 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| bridgehead atoms present | 5.0% | 1.6% | 0.035 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| has 3-ring | 4.7% | 0.0% | 0.047 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| has 4-ring | 3.7% | 0.0% | 0.037 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| has 5-ring | 51.3% | 28.1% | 0.231 | 0.00/1.00/1.00 | 0.00/0.00/1.00 |
| has 6-ring | 91.0% | 26.1% | 0.649 | 1.00/1.00/1.00 | 0.00/0.00/1.00 |
| has 7-ring | 5.2% | 30.2% | 0.251 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| has 8-ring | 0.3% | 0.0% | 0.003 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| has ring of 9+ | 1.2% | 0.0% | 0.012 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: amide | 36.6% | 6.8% | 0.298 | 0.00/0.00/1.00 | 0.00/0.00/0.00 |
| group: sulfonamide | 6.3% | 24.8% | 0.185 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: sulfone | 1.8% | 12.5% | 0.107 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: sulfoxide | 0.5% | 3.9% | 0.034 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: carboxylic acid | 15.6% | 0.8% | 0.148 | 0.00/0.00/1.00 | 0.00/0.00/0.00 |
| group: ester | 13.9% | 0.4% | 0.135 | 0.00/0.00/1.00 | 0.00/0.00/0.00 |
| group: ketone | 11.4% | 0.5% | 0.109 | 0.00/0.00/1.00 | 0.00/0.00/0.00 |
| group: aldehyde | 0.8% | 11.0% | 0.102 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: nitrile | 3.6% | 11.2% | 0.076 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: alkyne | 1.8% | 17.0% | 0.152 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: CF3 | 6.0% | 19.6% | 0.135 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: aryl halide | 23.7% | 0.4% | 0.233 | 0.00/0.00/1.00 | 0.00/0.00/0.00 |
| group: alkyl halide | 10.3% | 48.4% | 0.381 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: ether | 49.2% | 41.9% | 0.073 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: hydroxyl | 43.1% | 17.9% | 0.251 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: primary amine | 16.5% | 7.0% | 0.095 | 0.00/0.00/1.00 | 0.00/0.00/0.00 |
| group: secondary amine | 38.8% | 29.6% | 0.092 | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| group: tertiary amine | 41.5% | 7.2% | 0.343 | 0.00/0.00/1.00 | 0.00/0.00/0.00 |
| group: thioether | 7.5% | 51.9% | 0.444 | 0.00/0.00/0.00 | 0.00/1.00/1.00 |
| group: thiol | 0.5% | 8.4% | 0.079 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: N-N bond | 2.9% | 41.2% | 0.383 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: N-O bond | 5.3% | 38.2% | 0.329 | 0.00/0.00/0.00 | 0.00/0.00/1.00 |
| group: S-S or O-O bond | 0.4% | 0.0% | 0.004 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: cumulene | 0.0% | 0.5% | 0.005 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| group: aromatic ring | 84.1% | 2.6% | 0.815 | 0.00/1.00/1.00 | 0.00/0.00/0.00 |

Molecules with an atom neighbourhood that fewer than 3 reference molecules have: **87.3%** (reference itself, leave-one-out: 1.3%). Most frequent: `S[H0](-C,-N)` x754; `S[H0](-N,-N)` x346; `C[H1](-S,=N)` x230; `N[H1](-N,-S)` x173; `C[H1](-O,=N)` x165; `N[H0](-S,=N)` x163; `N[H0](-C,-N,-S)` x156; `N[H1](-N,-N)` x153.

Novelty (highest Tanimoto similarity, Morgan radius 2, to the reference):

| | mean | median | share >= 0.9 | share >= 0.7 | share < 0.4 |
|---|---|---|---|---|---|
| generated | 0.18 | 0.16 | 0.1% | 0.1% | 98.4% |
| reference, leave-one-out | 0.55 | 0.55 | 1.5% | 24.3% | 25.0% |
