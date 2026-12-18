# Pose test: HER2 crystal ligands cross-docked into 3PP0

Success = RMSD under 2 A to the crystal pose (symmetry-aware heavy-atom RMSD, no superposition). 5 entries x 3 random starting conformers = 15 runs per tool (3PP0 is self-docking). 'first pose' = the tool's own ranking (Vina / Uni-Dock: affinity; GNINA: CNN).

| tool | first pose within 2 A | mean RMSD of first pose | closest of the poses within 2 A | mean closest RMSD | GenScore-picked pose within 2 A | mean RMSD of GenScore pick |
|---|---|---|---|---|---|---|
| vina_cpu | 3 / 15 | 2.56 | 4 / 15 | 1.90 | 3 / 15 | 2.09 |
| unidock_balance | 2 / 15 | 2.62 | 6 / 15 | 2.07 | 4 / 15 | 2.19 |
| unidock_detail | 5 / 15 | 3.06 | 7 / 15 | 2.05 | 4 / 15 | 2.69 |
| gnina | 3 / 15 | 10.86 | 3 / 15 | 5.27 | 3 / 15 | 6.55 |
| gnina_m4 | 5 / 15 | 4.13 | 6 / 15 | 2.66 | 4 / 15 | 4.20 |
| gnina_auto | 3 / 15 | 3.38 | 5 / 15 | 2.13 | 3 / 15 | 2.46 |

## Per entry (first pose RMSD / closest, mean of the 3 conformers)

| entry | vina_cpu | unidock_balance | unidock_detail | gnina | gnina_m4 | gnina_auto |
|---|---|---|---|---|---|---|
| 3PP0 (self-docking control) | 0.7 / 0.7 | 1.2 / 0.7 | 1.2 / 0.8 | 1.1 / 0.8 | 0.7 / 0.7 | 0.7 / 0.7 |
| 3RCD (TAK-285, 3.2 A) | 2.8 / 2.5 | 2.5 / 2.5 | 2.9 / 2.4 | 2.8 / 2.5 | 3.3 / 2.5 | 2.6 / 2.1 |
| 7PCD (covalent inhibitor (docked as the reacted ligand), 1.8 A) | 2.6 / 2.2 | 2.5 / 2.4 | 2.3 / 2.2 | 21.6 / 9.8 | 5.4 / 4.1 | 2.7 / 2.2 |
| 8U8X (exon-20 YVMA mutant, 1.7 A) | 3.4 / 2.1 | 3.1 / 2.7 | 6.3 / 3.0 | 21.9 / 8.7 | 3.7 / 3.7 | 2.3 / 2.2 |
| 7JXH (allosteric-type inhibitor, 3.3 A) | 3.3 / 2.1 | 3.8 / 2.0 | 2.6 / 1.9 | 6.9 / 4.6 | 7.6 / 2.2 | 8.6 / 3.5 |
