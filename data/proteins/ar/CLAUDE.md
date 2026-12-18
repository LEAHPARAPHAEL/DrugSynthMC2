# docking/ar/

Androgen receptor (protein id `ar`) docking inputs. Data only, no code.

- `ar_box.txt`: Vina box of the CURRENT receptor (since 2026-12-07 `ar_2am9`, written by `preprocessing.prepare_receptors`: bounding box of the crystal testosterone + 5 A, in the PDB frame of 2AM9). `ar_box_ar_ap.txt` is the old box (center 2.936, -0.411, -14.565; size 15³) that belongs to `ar_ap`.
- `ar_cluster_box.txt`: box for the cluster structures (center 9.874, 0.342, 0.805; size 15³). **Not referenced by any code.**
- `ar_structures/`
  - `ar_2am9.pdb` / `.pdbqt` / `.json`: **the receptor docked since 2026-12-07**: wild-type AR ligand-binding domain, PDB 2AM9 chain A (testosterone, 1.64 A; also the DUD-E receptor), cleaned and converted by `preprocessing.prepare_receptors`. Redocking of its own testosterone: -10.9 kcal/mol, 0.26 A (3 of 3 seeds).
  - `ar_ap.pdb` / `ar_ap.pdbqt`: the receptor used before (provenance unknown; wild-type sequence, but not a copy of any PDB entry, and its pocket side chains Phe697, Phe747, Thr877, Phe878 differ from every hormone-bound crystal; it does not redock testosterone, see `evaluation/docking_audit/CLAUDE.md`). Kept for reproducing old results: `vina.receptor_files: {ar: ar_ap.pdbqt}` plus the box copy `ar_box_ar_ap.txt` renamed to `ar_box.txt`.
  - `AR_clusters_1..5.pdb` / `.pdbqt`: five clustered receptor conformations (note capital `AR_`).
  - `ar_box.cxs`: removed 2026-12-17 (7 MB ChimeraX session of the box, viewer file only; `ar_box.txt` has the box).

Receptor resolution: `vina.receptor_files["ar"]` (default `ar_2am9.pdbqt`; `ar_ap.pdbqt` until 2026-12-06, chosen by the owner on 2026-12-02). The `AR_clusters_*` files and `ar_cluster_box.txt` are unused; open question whether the 5 cluster receptors should be docked as an ensemble (the vestigial `num_files`/`cluster_index` logic suggests that was once the idea).
