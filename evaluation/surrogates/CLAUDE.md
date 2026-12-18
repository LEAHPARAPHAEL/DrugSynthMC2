# evaluation/surrogates/

Benchmark of pretrained neural surrogates against the real oracles (2026-12-06), and the Boltz-2 setup and benchmark (2026-12-08). Question: can BALM replace Vina and DeepSA replace AiZynthFinder? **Answer: no, neither was adopted** (details below; the old long text is in `docs/archive/2026-12-16_before_cleanup/evaluation/surrogates/CLAUDE.md`). The models run in their OWN environments (`~/.cache/dsmc-benchmark/env-balm`, `env-deepsa`, `env-boltz`; `docs/SETUP.md` section 4); the stages talk through CSV files in `result/surrogates/`.

| Script | Environment | Purpose |
|---|---|---|
| `sequences.py`, `generate.py` | project | protein sequences of the docked receptors; generator molecules (`nmcs_l1` = NMCS level 1 with Lipinskiness, `playout` = prior playouts) |
| `label_oracles.py` | project + AiZynthFinder, `vina`, `scrub.py` | Vina and AiZynthFinder labels with the search's own code (resumable) |
| `predict_balm.py`, `predict_deepsa.py`, `balm_sanity.py` | `env-balm`, `env-deepsa` | BALM pKd (use the FULL-LENGTH sequences, `pred_balm_full.csv`), DeepSA p(hard) |
| `compare.py`, `dude.py` | project | agreement / AUROC tables; DUD-E check for AR |
| `finetune/{data,run,report,generator_check,proj_sweep}.py` | `env-balm` / project | fine-tuning test on 2 594 ChEMBL AR ligands, scaffold split |
| `boltz2.py` | project (`prepare`, `collect`) + `env-boltz` (`boltz predict`) | Boltz-2 on a molecule set: YAML per molecule with the precomputed MSA; `pred_boltz2.csv` (value = log10 IC50 in uM, pic50 = 6 - value, binder probability) |

## Findings (AR / HER2, generator molecules)

- **DeepSA is a weak proxy for AiZynthFinder** (its labels come from Retro*, not AiZynthFinder): AUROC 0.74 for "unsolved", **RDKit SA score 0.94**, heavy atoms alone 0.82. AiZynthFinder solves only 19.5 % of generator molecules (98.5 % unsolved above 26 heavy atoms), so the SA score became the synthesizability term of every reward.
- **BALM disagrees with Vina and cannot separate DUD-E AR actives from decoys** (AUROC 0.51 / 0.49); fine-tuning test: its BindingDB pretraining does not help (ChemBERTa alone, and a plain random forest on ECFP4, are as good or better; potent-vs-weak AUROC 0.9 for RF), and the generator's molecules lie far outside every training set (nearest-neighbour Tanimoto 0.23 vs 0.58 for held-out ChEMBL ligands; models agree poorly with each other). The BALM paper's few-shot gains were not reproduced on AR. BALM released data hold only 13 AR and 33 HER2 ligands.
- Neither oracle result transfers: judge any surrogate prospectively on molecules the search produces, never on random splits of known ligands.

## Boltz-2 setup notes (so they are not repeated)

Co-folding model with an affinity head (`affinity_pred_value`, `affinity_probability_binary`); environment `env-boltz` (boltz 2.2.1, **torch 2.5.1+cu124**: `pip install boltz` pulls torch 2.15 / CUDA 13, which segfaults on the WSL2 driver), cache `~/.boltz` (6 GB).
- **Never `--use_msa_server`** (the public ColabFold server queued a job for > 35 minutes with no error). Build the alignment once through the API (`POST https://api.colabfold.com/ticket/msa`, poll `/ticket/<id>`, `GET /result/download/<id>`, about 4 minutes) and pass it as `msa:` in each YAML (`boltz2.py prepare --msa`). The HER2 kinase-domain alignment (residues 706-993, 11 760 sequences) is `data/proteins/her2/boltz2.a3m`.
- **`--no_kernels` is required** (`cuequivariance_torch` not installed). A cut-off download leaves a truncated checkpoint that only fails at the affinity step; compare sizes with Hugging Face and resume with `curl -C -`.
- Cost on the RTX 4060 (8 GB), default settings: 70-90 s per molecule on the benchmark but 3-5 minutes for typical generated molecules after about 5 minutes of start-up; large ligands (> ~50 heavy atoms) run out of GPU memory (restart and resume: Boltz skips finished predictions). Reduced settings (`--diffusion_samples_affinity 1 --recycling_steps 1 --sampling_steps 50 --sampling_steps_affinity 50`) keep Spearman 0.97 and are about 5x cheaper (`EXPERIMENTS.md` 3.22).
- Benchmark: binders vs decoys AUROC 0.96 (probability), 0.91 (pIC50); with a swapped protein see `EXPERIMENTS.md` 3.22 / 3.23. `python -m evaluation.docking_audit.enrichment boltz --boltz <folder>`.

Tests: `tests/test_surrogate_benchmark.py`.
