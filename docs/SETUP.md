# Setting up a machine for DSMC (code, environments, tools, data)

Written 2026-12-16 from the working setup of the development machine (WSL2 Ubuntu, RTX 4060 8 GB, 12 cores, 15 GB RAM). Everything the experiments need that is NOT in git is listed here, with how to rebuild it or where it must be copied from. Exact package lists of every environment are in `docs/setup/freeze/`, the two patches to third-party clones in `docs/setup/*.patch`. `docs/HANDOVER.md` says what the project is and where it stands.

Rules that apply everywhere: run every command from the **repo root** (all data paths are relative to it); the repo root is the import root (`python -m main.run_campaign ...`); never `pip install` the repo as a library; never run `python -m compileall`.

## 0. What you need to get the full picture

| Kind | Where | In git? | Rebuild or copy |
|---|---|---|---|
| Code, `configs/`, `README.md`, `EXPERIMENTS.md`, `LEADS.md`, `ROADMAP.md`, `docs/` | repo | yes | `git clone` |
| `CLAUDE.md` files (root and per folder) | repo | yes (since 2026-12-17) | `git clone` |
| `tests/` (the whole test suite, 670 KB) | repo | yes (since 2026-12-17) | `git clone` |
| `data/drugs`, `data/ngrams`, `data/proteins`, `data/rf` (without `rf/models`) | repo | yes (since 2026-12-17) | `git clone` |
| `data/buffers` (the labels), `data/models`, `policies`, `nets`, `aizynth`, `targets`, `graph` | repo folder | **no** | buffers: bundle; the rest rebuilt (section 6) |
| `result/` summaries (csv, md, json, txt, yaml, png) and `campaign/<protein>/<run>/{rounds.jsonl, report.md, state.json, log}` | repo | yes | `git clone` |
| `result/` Boltz arrays and poses, docking work folders, logs; `campaign/.../round_*/` | repo folder | **no** | not needed (rerun) / bundle for a run that is to be resumed |
| Python environments, binaries, third-party clones, Boltz weights | `~/.cache/dsmc-benchmark/`, `~/.boltz/`, `~/.cache/huggingface/` | no | sections 1-5 |
| Claude Code memory and old plan file | `~/.claude/projects/-home-raph-dsmc/memory/`, `~/.claude/plans/` | no | bundle |

## 1. Machine requirements

Linux (or WSL2) with an NVIDIA GPU; **CUDA 12.x wheels only** (torch 2.5.1 + cu124 is the build that works; on the development machine newer torch builds (2.15 / CUDA 13) segfault at `torch.cuda.is_available()` under the WSL2 driver). 8 GB of GPU memory runs everything but large ligands in Boltz-2 (a GPU shared between Uni-Dock and Boltz-2 does not fit: run them one after the other). `uv` for Python environments (`curl -LsSf https://astral.sh/uv/install.sh | sh`), `git`, `obabel` (`sudo apt install openbabel`; the system 3.1.1 is what the code calls). Python 3.11 for the project, 3.10 and 3.12 for the side environments (uv downloads them).

## 2. The project environment `.venv` (Python 3.11)

```bash
cd <repo root>
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .             # numpy, pyyaml, rdkit, aizynthfinder==4.4.1, scikit-learn (pyproject.toml)
uv pip install --python .venv/bin/python "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
uv pip install --python .venv/bin/python "torch_geometric==2.5.3" "transformers==4.46.3" pandas scipy joblib pytest
```

Pins that matter (all of them were learned the hard way): **`numpy<2`** (aizynthfinder 4.4.1 pins 1.26.4), **`pyarrow<21`** (pyarrow 26 needs NumPy 2 and aizynthfinder fails with ImportError, every score becomes 1000.0), `rdkit` 2023.9.6 (what aizynthfinder resolves to; the golden test file was made with it, a different major version can shift Lipinskiness by 1e-9). `docs/setup/freeze/dsmc-venv.txt` is the full list of the working environment (`uv pip install -r` it for an exact copy; drop the `-e` line, install the repo with the first command). The ChemBERTa weights (`DeepChem/ChemBERTa-77M-MTR`) are downloaded from Hugging Face on first use into `~/.cache/huggingface`.

Check: `OMP_NUM_THREADS=1 .venv/bin/python -m pytest -p no:cacheprovider tests -x -q` (about 1 minute, needs the `tests/` folder from the bundle and `data/drugs/standardized.csv` for the graph tests; one test, `test_surrogate_offline.py::test_collect_then_evaluate_a_learnable_target`, fails on the unmodified code and is always deselected). `tests/golden/baseline.json` must stay unchanged.

## 3. Binaries and third-party clones (`~/.cache/dsmc-benchmark/`)

The config defaults point here (`oracle.unidock.binary`, `oracle.gnina.binary`, `oracle.genscore.python` / `.repo`, `oracle.boltz2.binary`); on another machine either use the same layout or set the paths in the YAML.

| Piece | Path | How |
|---|---|---|
| Uni-Dock 1.1.0 | `unidock/unidock` | GitHub release `dptech-corp/Uni-Dock`, asset `unidock-1.1.0-cuda120-linux-x86_64` (10 MB, runs on the WSL2 GPU with no other install; releases 1.1.3 / 1.2.0 have no binaries). `chmod +x`. |
| GNINA 1.3.3 | `rescoring/gnina` | the static CUDA 12.8 binary of the `gnina/gnina` GitHub release (2 GB, works with the WSL2 driver). `chmod +x`. |
| AutoDock Vina 1.2.7 (CPU) | `bin/vina` | the release binary of `ccsb-scripps/AutoDock-Vina`. Only the `vina` scorer and some benchmarks use it; the campaigns do not. |
| GenScore | `rescoring/GenScore` | `git clone https://github.com/sc8668/GenScore.git`, commit `5c392bd`; then `git apply docs/setup/genscore.patch` (puts the batch index tensor on the device of the mask; without it GenScore fails on a recent torch). Weights are in the clone (`trained_models/`). |
| PIGNet2 (optional, benchmark only) | `rescoring/PIGNet2` | `git clone https://github.com/mseok/PIGNet2.git`, commit `6cf5a26`; `git apply docs/setup/pignet2.patch`; needs a small adapter for `dimorphite_dl` 2.x (see `evaluation/rescoring/CLAUDE.md`). Not used by any campaign. |
| BALM, DeepSA (optional, benchmark only) | `BALM/`, `DeepSA/` | shallow clones of `meyresearch/BALM` (`c0a4ecb`) and `Shihang-Wang-58/DeepSA` (`eaaa6a5`). Not used by any campaign. |

## 4. Side environments (own interpreters, they must not share the project's `.venv`)

All made with `uv venv --python <v> ~/.cache/dsmc-benchmark/<name>` then `uv pip install --python <name>/bin/python ...`. Exact lists: `docs/setup/freeze/<name>.txt`.

- **`env-genscore`** (Python 3.10; **needed by every campaign**: it runs the GenScore worker): torch `2.5.1+cu124` from the cu124 index, `torch-geometric==2.5.3`, `torch-scatter==2.1.2+pt25cu124` from the PyG wheel index (`--find-links https://data.pyg.org/whl/torch-2.5.0+cu124.html`), `numpy==1.26.4`, `pandas`, `scipy`, `scikit-learn`, `rdkit`, `biopython`, `prody`, `MDAnalysis==2.9.0`, `openbabel-wheel`. Check: `~/.cache/dsmc-benchmark/env-genscore/bin/python -c "import torch, torch_geometric, torch_scatter; print(torch.cuda.is_available())"`.
- **`env-boltz`** (Python 3.12; the Boltz-2 audit / checks): `uv pip install boltz==2.2.1` then **force `torch==2.5.1` from the cu124 index and uninstall any `nvidia-*-cu13` packages** (a plain `pip install boltz` pulls torch 2.15 / CUDA 13, which segfaults on the WSL2 driver). `numpy==1.26.4`. Always run with `--no_kernels` (`cuequivariance_torch` is not installed). Cache `~/.boltz` (6 GB: `boltz2_conf.ckpt`, `boltz2_aff.ckpt`, CCD `mols`; downloaded by the first `boltz predict`; a download cut off by a restart leaves a truncated checkpoint with no error until the affinity step: compare with the size on Hugging Face and resume with `curl -C -`). `env-boltz-k` (torch 2.8 + cuequivariance kernels) gave only 8 % and is not needed.
- **`env-dock`** (Python 3.12): `molscrub` (provides `scrub.py`, used by the Vina scorer's ligand preparation; the campaign oracle prepares ligands with RDKit instead). Optional.
- `env-pignet2` (3.10), `env-balm` (3.12, transformers 4.46.3, peft 0.13.2), `env-deepsa` (3.12, autogluon.multimodal 1.2, `setuptools<81`): benchmark-only (`docs/setup/setup_envs_balm_deepsa_dock.sh` is the original script for the last three plus env-dock).

## 5. AiZynthFinder data

`data/aizynth/` (754 MB): `uspto_model.onnx`, `uspto_templates.csv.gz`, `uspto_ringbreaker_model.onnx`, `uspto_ringbreaker_templates.csv.gz`, `zinc_stock.hdf5` (and an unused `uspto_filter_model.onnx`). Download with AiZynthFinder's own tool: `.venv/bin/download_public_data data/aizynth` (it writes a `config.yml`; the repo's `configs/aizynth_config.yml` is the one the code uses and names these files under `data/aizynth/`; relative paths are relative to the working directory). AiZynthFinder is only used by the `aizynthfinder` scorer and by `evaluation/top_check.py`.

## 6. Local data that is not in git (`data/`)

| Path | What | Rebuild |
|---|---|---|
| `data/drugs/chembl_drugs.csv`, `proteiniq_drugs.csv` | the raw drug lists (ChEMBL "Drugs" export, `;`-separated; ProteinIQ FDA-approved list) | **manual downloads, not reproducible from the repo: copy from the bundle** |
| `data/drugs/standardized.csv` | 9 348 standardized drugs: the reference of the graph generator, the prior and the evaluation | `python -m preprocessing.standardize` (needs the two raw files) |
| `data/ngrams/*.json` | n-gram tables of the token generator (default `ngram_db_app_inv.json`) | **provided by the owner, not reproducible: copy from the bundle** (only needed for `generator: tokens`) |
| `data/proteins/<p>/` | receptor PDBQT, Vina box, GenScore pocket, provenance json, `boltz2.a3m` for her2 | `python -m preprocessing.prepare_receptors [--protein her2 ar esr1 | --all]` (needs network for RCSB and `obabel`); the HER2 alignment `data/proteins/her2/boltz2.a3m` is rebuilt with the ColabFold API (steps in `evaluation/surrogates/CLAUDE.md`; never use Boltz's `--use_msa_server`, it can queue for an hour) or copied |
| `data/targets/` | 25 MB of PDB entries (`manifest.csv`) of AR, ESR1, CDK, ... | downloaded from RCSB by the preparation scripts when missing |
| `data/graph/` | cached graph-generator model + prior (`model_<digest>.json`, `prior_<digest>.json`) | automatic at the first graph run: model 4 s, prior about 75 s on 8 processes. Safe to delete. |
| `data/rf/ar_ligands.csv`, `result/docking_audit/her2_enrichment/chembl_her2.csv` | ChEMBL ligand sets (AR; HER2: 2 231 ligands, pChEMBL) | `evaluation/docking_audit/enrichment.py prepare` (needs network) |
| `data/models/`, `data/buffers/`, `data/policies/`, `data/nets/` | the models, labelled buffers and policies of every campaign run (7 GB, 3 GB, ...) | **results of campaigns (the buffers are the expensive part: each label costs oracle GPU time); copy `data/buffers/her2/` at least** |

## 7. Smoke checks after setup

```bash
.venv/bin/python -m main.run_search --config configs/graph_nmcs.yml            # graph generator, first start fits the model and prior
# oracle chain on 20 molecules (needs data/proteins/her2, Uni-Dock, GNINA, env-genscore):
.venv/bin/python -m pytest -p no:cacheprovider tests/test_oracles.py -q         # fake tools only
# real tools: see configs/campaign_sample_net4.yml and run one round with campaign.rounds: 1
```

A campaign: `timeout 28800 .venv/bin/python -m main.run_campaign --config configs/<file>.yml` (resumable: the same command continues at the stage it stopped in; `state.json` in `campaign/<protein>/<name>/`). Run as a background job, never sleep-poll.

## 8. Moving to another computer

Git carries the code, docs, `tests/`, every `CLAUDE.md`, the small inputs of `data/` and the summaries of `result/` and of the campaign runs (`.gitignore` explains each rule). `bash docs/make_bundle.sh [out.tar.gz] [RUN ...]` writes `~/dsmc_transfer_bundle.tar.gz` with what git does not carry: `data/buffers` (every raw oracle label of every run, about 300 MB, 55 MB compressed), the per-round folders and logs of the campaign runs, the Claude Code memory and plan files, a manifest, and the models / policies / nets of the runs named after the output file (only needed to RESUME such a run). **Unpacking on the new machine:** `git clone` the repo, copy `dsmc_transfer_bundle.tar.gz` into the repo root (or `~`), then from the repo root

```bash
bash docs/unpack_bundle.sh -n                 # dry run: checks the archive, shows its manifest and what it holds, writes nothing
bash docs/unpack_bundle.sh                    # unpack: files with the same name are OVERWRITTEN, everything else is left alone
bash docs/unpack_bundle.sh other/path.tar.gz  # a bundle somewhere else;  --no-claude  skips the Claude memory / plan files
```

It writes `data/buffers/`, `campaign/` (and `data/models|policies|nets/<run>` when the bundle was made with run names) into the repo, the Claude memory into `~/.claude/projects/<repo path with / replaced by ->/memory/` (so it is found whatever the new path is) and the plans into `~/.claude/plans/`. It refuses to run when the archive holds anything but those folders (absolute or `..` paths) and while a campaign is running on that machine (it would overwrite the buffer being appended to). The manifest names the git commit the bundle was made at: check out a commit that is not older. Then sections 2-5 rebuild the environments. Models of finished campaigns (7 GB) and policies (3 GB) are NOT carried: the next round retrains them from the buffers.

## 9. Housekeeping procedure: what to keep, compress, leave out of git, drop (written 2026-12-17; follow it before every commit that precedes a change of machine)

**Order.** (1) Let running campaigns finish (or stop them at a round boundary): a buffer or `rounds.jsonl` copied mid-write can end in a cut line. (2) Update the docs (`EXPERIMENTS.md` section for the run, root `CLAUDE.md` change log, `docs/HANDOVER.md`, the folder `CLAUDE.md`). (3) Run the tests (`CUDA_VISIBLE_DEVICES=` prefix, see root `CLAUDE.md`). (4) Do the table below. (5) `git status --short | grep -c '^??'`, then size check: `git ls-files --others --exclude-standard | xargs -d '\n' stat -c %s | awk '{s+=$1} END{print s/1e6" MB"}'` and `git ls-files -z | xargs -0 stat -c '%s %n' | sort -rn | head` (nothing above about 10 MB; GitHub refuses 100 MB). (6) The owner commits; then `bash docs/make_bundle.sh ~/dsmc_transfer_bundle.tar.gz <run to resume, if any>` and copies it over by hand (scp / drive), NOT through git.

| Kind | Examples | Action |
|---|---|---|
| **Keep in git** | code, `configs/`, `docs/`, `tests/`, every `CLAUDE.md`, `EXPERIMENTS.md`; `data/drugs` (raw lists cannot be re-downloaded), `data/ngrams`, `data/proteins`, `data/rf/*.csv`; `result/**` csv / md / json / txt / yaml / png (the Boltz labels in `results.csv` are the only record of hours of GPU time); `campaign/<p>/<run>/{rounds.jsonl, report.md, state.json, <run>.log}` | commit; check that no file exceeds about 10 MB |
| **Compress, carry by hand (bundle), never git** | `data/buffers/<p>/<run>/labels.jsonl` (300 MB, gzip 7x), the per-round folders `campaign/**/round_*/` of a run still to be resumed, models of that run, Claude memory and plans | `docs/make_bundle.sh`; do not re-commit a growing buffer (git stores a full copy per change). Git-LFS is not worth it: the buffers change at every chunk and the free quota is 1 GB |
| **Rebuild on the other machine** | `data/models`, `policies`, `nets` of finished runs (retrained from the buffers), `data/aizynth` (download, section 5), `data/targets` (RCSB), `data/graph` (cache, 80 s), `.venv` and the side environments, binaries, `~/.boltz` weights, `data/rf/models` (`evaluation/her2_rf.py`) | nothing to carry; the recipes are in sections 1-6 |
| **Drop (delete from the working tree)** | `*:Zone.Identifier` (Windows download markers), `campaign/**/round_*/` of FINISHED runs (the labels are in the buffer, the metrics in `rounds.jsonl`; only the driver reads these folders, and only for the round in progress), old viewer files (`.cxs` ChimeraX sessions), `result/**/work/`, `result/**/boltz/` raw predictions, `.npz` / `.cif` / `.sdf` / `.pdbqt` pose and array dumps of analyses that are written up, models / policies / nets of superseded runs, `score_cache/`, scratch files | delete; anything tracked stays recoverable from the last commit (`git checkout -- <path>`) |
| **Decide with the owner** | `docs/archive/` (1.1 MB, the pre-cleanup docs), `result/*_before_*` snapshots, the legacy configs kept "for reproducibility", the unused `AR_clusters_*` conformations | ask before deleting; they are small |

**Compressing results worth keeping but too big for git** (for instance the Boltz poses of a batch that a later hinge or pose analysis needs): `tar czf result_<name>.tar.gz result/<folder>` into the bundle's side, not into the repo; note the file name in `EXPERIMENTS.md` next to the result it backs.

**Rule of thumb.** A file goes to git when it is text, below about 10 MB, and either not rebuildable or the only record of a measurement; a file goes to the bundle when rebuilding it costs oracle or GPU time; everything else is rebuilt from the recipes or dropped.

## Control receptors of the protein-swap tests (2026-12-17)

`python -m preprocessing.prepare_receptors --protein egfr cdk6 akt1 parp1` (needs `obabel`; PDB entries come from `data/targets/<GENE>/<PDB>.pdb`, EGFR 1M17 is downloaded from RCSB on first use). The older `esr1` and `ar` receptors had no GenScore pocket file (`<receptor>_pocket.pdb`); `evaluation/docking_audit/protein_swap.py` needs it, so re-run `--protein esr1 ar` into a scratch `--proteins-dir` and copy only the two pocket files (the receptors come out identical except for a REMARK line).

