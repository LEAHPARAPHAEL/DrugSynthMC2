# docking/her2/

HER2 (protein id `her2`) docking inputs. Data only, no code.

- `her2_box.txt`: Vina box of the CURRENT receptor (since 2026-12-07 `her2_3pp0`: bounding box of the crystal inhibitor + 5 A). `her2_box_her2_kd.txt` is the old box (center -8.227, -2.192, -1.840; size 15 x 15 x 18) that belongs to `her2_kd`.
- `her2_structures/`
  - `her2_3pp0.pdbqt` / `.pdb` / `.json`: **the receptor docked since 2026-12-07**: PDB 3PP0 chain A, human HER2 kinase domain (residues 706-993, one gap 879-882) with a reversible ATP-site inhibitor (TAK-285 analogue, 03Q), 2.25 A. The construct has three engineered surface mutations (M706A, Q711L, M712L; 18, 10 and 7 A from the ligand); every HER2 kinase structure in the PDB with a drug-like ligand has them (7PCD too). Redocking of its own inhibitor: -11.35 kcal/mol, 0.71 A (3 of 3 seeds). 7PCD (covalent inhibitor, 1.77 A) was tried and redocks worse (1.86 A).
  - `her2_kd.pdbqt`: the receptor used before (provenance unknown, not validated). Kept; to use it put `vina.receptor_files: {her2: her2_kd.pdbqt}` and `her2_box_her2_kd.txt` back as `her2_box.txt`.
  - `her2_box.cxs`: ChimeraX session of the box (125 KB, binary).

Receptor resolution: `vina.receptor_files["her2"]` (default `her2_3pp0.pdbqt`; `her2_kd.pdbqt` until 2026-12-06).
