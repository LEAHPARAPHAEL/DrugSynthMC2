# evaluation/surrogates/

Benchmark of neural surrogates against the real oracles (added 2026-12-06). Question: can BALM replace Vina and DeepSA replace AiZynthFinder as the scorers of the search? The models run in their OWN environments (they pin different torch / transformers / autogluon versions and must not touch the project's `.venv`); the stages talk through CSV files in `result/surrogates/`.

| Step | Script | Environment | Output |
|---|---|---|---|
| 0 | `sequences.py` | any | `sequences.json` (protein sequences of the docked receptor files: AR 249 residues, HER2 270) |
| 1 | `generate.py` | project (`.venv` / scratch venv) | `molecules.csv`: `nmcs_l1` = NMCS level 1, Lipinskiness only, `width` 8, graph generator; `playout` = prior playouts (wider control population) |
| 2 | `label_oracles.py` | project `.venv` (real AiZynthFinder) + `vina` and `scrub.py` on PATH | `labels_vina_<protein>.csv`, `labels_aizynthfinder.csv` (the search's own code: `scoring.vina.docking_score`, `AiZynthScorer`; resumable) |
| 3a | `predict_balm.py` | `env-balm` | `pred_balm.csv` (pKd per protein) |
| 3b | `predict_deepsa.py` | `env-deepsa` | `pred_deepsa.csv` (p(hard)) |
| 4 | `compare.py` | numpy only (+ RDKit for the SA score) | `report.md`, `summary.json` (`--balm pred_balm_full.csv` for the full-length-sequence predictions) |
| DUD-E | `dude.py` | `prepare` / `compare`: project env | `result/surrogates/dude/` (80 molecules, docked by Vina) and `dude_large/` (269 actives + 2 000 decoys, BALM only): AUROC of BALM / Vina / size controls for actives vs property-matched decoys of the androgen receptor |
| fine-tune | `finetune/{data,run,report,generator_check}.py` | `run` / `generator_check`: `env-balm`; `data` / `report`: project env | the fine-tuning test (see below): `result/surrogates/finetune/` |
| Boltz-2 | `boltz2.py` | `prepare` / `collect`: project env; `boltz predict`: `env-boltz` | `<out>/inputs/m<i>.yaml`, `<out>/pred_boltz2.csv` (value = log10 IC50 in uM, pic50 = 6 - value, binder probability); setup notes below |
| check | `balm_sanity.py` | `env-balm` | BALM Pearson / Spearman on its own BindingDB rows (0.71 / 0.65 on 1 500 rows) |

## Environments (outside the repo, `~/.cache/dsmc-benchmark/`)

`env-balm` (Python 3.12, torch 2.5.1+cu124, transformers 4.46.3, peft 0.13.2; newer transformers need a newer torch, and the default torch 2.15 / CUDA 13 wheel segfaults at `cuda.is_available()` under this WSL driver), `env-deepsa` (Python 3.12, `autogluon.multimodal==1.2`, torch 2.5.1+cu124, `setuptools<81` for `pkg_resources`), `env-dock` (`molscrub` -> `scrub.py`), `bin/vina` (AutoDock Vina 1.2.7 release binary, CPU), `BALM/` and `DeepSA/` (shallow clones of the repositories; DeepSA's weights are in its repo, BALM's are downloaded from Hugging Face on first use). Recreate with `setup_envs.sh` there. Run the labeling with `PATH=~/.cache/dsmc-benchmark/env-dock/bin:~/.cache/dsmc-benchmark/bin:$PATH`. Model files are pickles (torch `.bin`, AutoGluon `model.ckpt`): they come from the authors' public repositories and were not audited.

## What the two models are (checked 2026-12-06; the BALM paper was read on 2026-12-06 from a copy the owner attached; before that its details came from the repository README and code)

- **BALM** (Gorantla et al., J Chem Inf Model 65, 2025; `meyresearch/BALM`, MIT; weights `BALM/bdb-cleaned-r-esm-lokr-chemberta-loha-cosinemse` and a LeakyPDB variant on Hugging Face; benchmark data CC-BY-4.0). ESM-2 150M (protein) + ChemBERTa-2 77M-MTR (SMILES), LoKr/LoHa adapters, linear projections to 256 dims, cosine similarity mapped linearly to pKd 2..10, trained on BindingDB experimental affinities (the released benchmark subset has 24 700 pairs, 1 071 targets). Its own claims: generalises to unseen drugs / scaffolds / targets, and (abstract) outperforms traditional ML and docking in few-shot settings (USP7, Mpro). Per the paper's body: the few-shot comparison (projection layer only trained, 20 % of 1.8-2 k ligands, apparently a random split) is against Gaussian processes, which are "similar or even better" with ECFP8; the Vina comparison is zero-shot on crystal poses (LP-PDBBind), and zero-shot BALM is worse than Vina on the free-energy benchmark. See the root change log, "BALM paper read". Only 13 AR and 33 HER2 ligands are in the released BindingDB subset, so AR / HER2 predictions are zero-shot generalisation from related targets.
- **DeepSA** (Wang et al., J Cheminform 15, 2023; `Shihang-Wang-58/DeepSA`, MIT badge): SmELECTRA classifier, easy / hard to synthesize. 800 000 training molecules; labels from the retrosynthesis planner **Retro*** (easy = route of at most 10 steps, hard = more or none) for 150 000 ChEMBL / GDBChEMBL molecules, plus 650 000 from SYBA (purchasable ZINC molecules vs Nonpher-generated hard molecules). So its labels are NOT AiZynthFinder's. Sanity check in this environment: AUROC 0.907 on 400 molecules of the repository's test set TS3 (paper: about 0.9).
- GASA (`cadd-synthetic/GASA`, GPL-2.0, weights in the repo, DGL 0.7 / torch 1.5 era, last commit 2023, labels from Retro*-like planning) was not run: old pinned dependencies, and DeepSA is its successor by the same line of work.

BALM input: its training data has FULL-LENGTH sequences (AR 920, HER2 1255 residues); `sequences_full.json` has them (UniProt), `sequences.json` has the docked constructs. Use `pred_balm_full.csv`.

`finetune/proj_sweep.py`: learning-rate sweep of the projection-only variant (see the root change log, "BALM paper read").

HER2 re-check with the 3PP0 receptor (2026-12-08): `result/surrogates/her2_3pp0/` (BALM vs Vina Spearman +0.2, none after removing size), see the root change log.

Results and conclusions: see the root `CLAUDE.md` change log entry of 2026-12-06 and `result/surrogates/report.md`.

## Fine-tuning test (`finetune/`)

`python -m evaluation.surrogates.finetune.data` (ChEMBL AR ligands + split), then `~/.cache/dsmc-benchmark/env-balm/bin/python -m evaluation.surrogates.finetune.run` (about 30 minutes: 164 runs, 4 seeds x 4 sizes x with/without decoys x 5 models), `python -m evaluation.surrogates.finetune.report`, and `.../finetune.generator_check` (4 minutes). Models: `zero_shot`, `balm_ft`, `chemberta`, `scratch`, `rf_ecfp`, `ridge_balm` (definitions in `run.py`'s docstring). Findings: root `CLAUDE.md` change log, 2026-12-06 "fine-tuning test". In short: BALM's BindingDB pretraining does not help, a random forest on ECFP4 matches or beats every neural model, and none of them is determined by the data on the generator's molecules (nearest-neighbour Tanimoto 0.23 to the training ligands, models disagree).

## Boltz-2 (added 2026-12-08; setup notes, results in the root change log)

Co-folding model with an affinity head (`affinity_pred_value` = log10 IC50 in uM, lower = stronger; `affinity_probability_binary`). Environment `~/.cache/dsmc-benchmark/env-boltz` (boltz 2.2.1, **torch 2.5.1+cu124**: `pip install boltz` pulls torch 2.15 / CUDA 13, which segfaults on this WSL driver; reinstall `torch==2.5.1` from the cu124 index and uninstall `nvidia-*-cu13` packages afterwards). Cache `~/.boltz` (6 GB: CCD `mols`, `boltz2_conf.ckpt` 2.29 GB, `boltz2_aff.ckpt` 2.06 GB).

Things that cost time on 2026-12-08, so they are not repeated:
- **Do not use `--use_msa_server`.** The public ColabFold server queued the job for more than 35 minutes (the process idles at about 5 % CPU, with no error). One HER2 query submitted by hand (`POST https://api.colabfold.com/ticket/msa`, poll `/ticket/<id>`, `GET /result/download/<id>`) took 4 minutes; the same alignment serves every molecule, so build it once and pass it as `msa:` in the YAML (`boltz2.py prepare --msa`). The one for the HER2 kinase domain is `result/docking_audit/her2_enrichment/boltz2/her2_kd.a3m` (uniref + bfd/mgnify, 11 760 sequences, query sequence = `sequences_kd.json`, residues 706-993 of the wild type).
- **`--no_kernels`** is needed (`cuequivariance_torch` is not installed; the default kernel path crashes at the first triangle multiplication).
- A download cut off (here by a PC restart) leaves a truncated checkpoint with no error until the affinity step ("failed finding central directory"); compare with the size on Hugging Face (`curl -I`) and resume with `curl -C -`.
- Cost on the RTX 4060 (8 GB), `--diffusion_samples 1 --recycling_steps 3`: about 70-90 s per molecule (structure + affinity) after about 5 minutes of start-up (loading both checkpoints), GPU utilisation only about 30 %.

Benchmark: `python -m evaluation.docking_audit.enrichment boltz --boltz <folder>` (AUROC of the binder probability and of the predicted pIC50 for binders vs decoys, next to the size controls and Vina on the same molecules).
