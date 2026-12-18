# evaluation/rescoring/

GNINA, GenScore, PIGNet2 and Uni-Dock on the HER2 binder / decoy benchmark of `evaluation/docking_audit/enrichment.py` (2026-12-09/10), next to Boltz-2 and Vina. Question: can a cheap pose-based scorer separate known binders from matched decoys as well as Boltz-2? This work chose the campaign's oracle (Uni-Dock + GenScore + GNINA-CNN rescoring, `oracles/`). One-off scripts, run from the repo root with `PYTHONPATH=.`; the full tables, the superseded first GNINA runs and the long agreement analysis are in `docs/archive/2026-12-16_before_cleanup/evaluation/rescoring/CLAUDE.md`.

Benchmark molecules: `result/docking_audit/her2_enrichment/molecules_80.csv` = 40 ChEMBL HER2 binders (pChEMBL >= 7) + 40 DUD-E kinase decoys matched on properties and dissimilar to the HER2 ligands.

| Step | Script | Environment | Output |
|---|---|---|---|
| 1 | `prepare.py` | project | `ligands/m<i>.sdf` (RDKit ETKDG + MMFF, neutral), `receptor.pdb` (3PP0 chain A), `ref_ligand.pdb` (crystal inhibitor 03Q), `pocket_10.0.pdb`, `box.json` |
| 2 | `dock_gnina.py` | project (GNINA binary) | `docked/m<i>.sdf` (9 poses with `CNNscore CNNaffinity ...`); **use `--autobox_ligand ref_ligand.pdb` (+4 A), not the Vina box + margin** (the first runs used box + 10 A and the CNN-ranked first pose was off the pocket in about half of the molecules; the corrected folders are `rescoring_auto/`) |
| 2' | `dock_unidock.py` | project (Uni-Dock + `obabel`) | `rescoring_unidock_<mode>/` laid out like step 2 so step 3b runs on it unchanged; pose-conversion helpers now live in `oracles/poses.py` |
| 3a / 3b | `score_pignet2.py` / `score_genscore.py` | `env-pignet2` / `env-genscore` | `pred_pignet2.csv`, `pred_genscore.csv` |
| 4 | `compare.py`, `compare_unidock.py`, `agreement.py`, `pose_test.py`, `prepare_variants.py`, `compare_prep*.py` | project | reports and `summary.json` next to the inputs (`--rescoring rescoring_auto` selects the corrected GNINA folder) |

Tools and how they are installed: `docs/SETUP.md` section 3 (GNINA 1.3.3, GenScore with `docs/setup/genscore.patch`, PIGNet2 with `docs/setup/pignet2.patch`, Uni-Dock 1.1.0). Model files are pickles from the authors' repositories, not audited. GenScore: score = summed probability, higher = better, pocket = `pocket_10.0.pdb`; seven released models, the campaign uses four (`GT_0.0_1`, `GT_ft_0.5_1`, `GT_ft_1.0_1`, `GatedGCN_ft_0.5_1`) and their mean. PIGNet2 output is an energy (lower = stronger).

## Results (80 molecules, AUROC binders vs decoys, 95 % bootstrap; one run each)

| Route | AUROC | Cost per molecule (4060) |
|---|---|---|
| **Boltz-2 binder probability** | **0.96** [0.90, 1.00] | 70-90 s (3-5 min at default on a busy GPU; 32-37 s at the reduced setting) |
| GNINA CNN affinity (autobox poses) | 0.86 [0.77, 0.93] | 15 s docking |
| GenScore (mean of 4) on GNINA poses | 0.85 [0.76, 0.94] | + 1 s per model |
| Uni-Dock `balance` poses + GenScore (mean of 4, top pose) | 0.85 [0.76, 0.93] in the first run, **about 0.78 on repeats** | 0.42 s docking + ~4 s GenScore (batch 80) |
| GNINA CNN rescoring of the Uni-Dock top pose | 0.80-0.81 | 0.05-0.09 s |
| PIGNet2 ensemble | 0.78 | 0.3 s |
| Uni-Dock Vina-type affinity alone | 0.68-0.71 | 0.4 s |
| the search's CPU Vina | 0.65 [0.52, 0.76] | 57 s |
| heavy atoms (control) | 0.61 | |

- **Single-run AUROCs of this benchmark carry about +-0.05 of GPU run-to-run noise.** Repeating Uni-Dock + GenScore on identical input gave 0.85, 0.78, 0.79 (other conformers 0.75, 0.77), so the honest figure for that route is 0.78; GNINA, PIGNet2 and Uni-Dock + GenScore are not separable at n = 80. Boltz-2 was not repeated. Size removal changes values by at most 0.05.
- **Caveats that apply to every DL scorer here:** PDBbind (and probably 3PP0 itself) overlaps the benchmark; binders are ChEMBL molecules and decoys ZINC molecules, so "ChEMBL-like vs ZINC-like" can help; the generator's molecules lie far from known ligands (nearest-neighbour Tanimoto 0.19) where none of these is validated. See also `EXPERIMENTS.md` 3.22 (Boltz-2's probability is largely a ligand prior).
- **Pose test** (`pose_test.py`, 5 HER2 kinase entries cross-docked into 3PP0, 3 conformers each): the first pose is within 2 A of the crystal pose in only 2-5 of 15 runs for every tool (CPU Vina 3, Uni-Dock `balance` 2 / `detail` 5, GNINA autobox 3); GNINA is not better than Vina at placement; GenScore re-ranking does not help; a near-native pose exists among the nine in 3-7 of 15. Self-docking works (0.7-1.2 A). Effectively 5 cases.
- **Uni-Dock on generated molecules:** its Vina-type score reproduces the search's CPU Vina ranking (Spearman +0.94, n = 99) at about 1/200 of the cost. The scorers disagree much more on generated molecules than on known binders: Vina-type scores agree with each other (+0.70 to +0.94), GenScore vs Vina-type about +0.33 to +0.44 and it depends on the pose set (+0.50 between its two), Boltz-2 agrees with none strongly (+0.27 to +0.40 with size removed). No generated molecule's median reaches the median known binder under any tool. Use the scorers as a panel; none is truth.
- **Ligand preparation:** RDKit (ETKDG + MMFF) is enough to rank generated molecules (same as the search's scrub pipeline, Spearman +0.94, 0.15 s vs 1.7 s per molecule); on the benchmark scrub scored 0.05-0.09 lower (cause unknown). The campaign oracle uses RDKit.
- **Vina-GPU cannot run on WSL2** (`clGetPlatformIDs` finds no platform; NVIDIA's WSL2 driver has no OpenCL). It needs a native Linux GPU node; Uni-Dock replaced it.

Tests: `tests/test_rescoring.py`.
