# data/proteins/esr1/

Estrogen receptor alpha (protein id `esr1`) docking inputs, added 2026-12-07; made by `preprocessing.prepare_receptors` (no hand-made files).

- `esr1_box.txt`: Vina box (bounding box of the crystal estradiol + 5 A, in the PDB frame of 2YJA; exhaustiveness 32).
- `esr1_structures/esr1_2yja.{pdb,pdbqt,json}`: PDB 2YJA chain B, wild-type ER alpha ligand-binding domain (245 residues, no gaps) with estradiol, 1.82 A (chain A of the entry is a stapled peptide at the coactivator site and is not part of the receptor). Agonist state (helix 12 closed over the pocket), like AR 2AM9. Redocking of its own estradiol: -11.07 kcal/mol, 0.48 A (3 of 3 seeds).

Done afterwards (2026-12-07): the antagonist state and the Y537S mutant are the separate proteins `esr1_antagonist` (3ERT), `esr1_y537s` (5DXE) and `esr1_y537s_antagonist` (7UJC), see `data/proteins/CLAUDE.md`. The original note, kept for the reasoning:

Not chosen, on purpose open: an antagonist-state receptor (tamoxifen 3ERT in `data/targets/ESR1/`, raloxifene 7UJC) for searching ER+ breast cancer antagonists/degraders, and the Y537S mutant (5DXE, 6PSJ, 7UJC), which resistant tumours carry. Add either as another protein folder (`esr1_antag/` with its own box) with `prepare_receptors --protein esr1 --pdb 3ERT --chain A --ligand OHT --proteins-dir ...` (check the ligand residue name and chain of the entry first).
