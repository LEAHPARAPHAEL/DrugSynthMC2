# DrugSynthMC2

DrugSynthMC is a computational drug discovery tool that uses Monte Carlo search to generate small molecules. It combines SMILES-based molecular generation with molecular docking (AutoDock Vina / Vina-GPU) and retrosynthesis assessment (AiZynthFinder) to explore potential drug candidates.

The code was revised by Rae Khan.

**Continuing the project or setting up a new machine:** read `docs/HANDOVER.md` (goal, state, next decisions), `docs/SETUP.md` (environments and tools) and `EXPERIMENTS.md` (results).

## Usage

```bash
pip install -e .            # installs the dependencies only; run every command from the repo root
python -m main.run_search --config configs/nmcs.yml          # generate molecules
python -m main.compare_methods --config configs/compare.yml  # compare the presets listed in that file
python -m main.run_campaign --config configs/campaign.yml    # active-learning campaign (surrogate + oracles)
python -m pytest tests                                       # tests (pip install -e .[test])
```

The only command-line option is `--config FILE`: a path, or the name of a file in `configs/` (`--config nmcs` works). **Everything else is a key of the YAML file.** A file only names the keys it changes; the others keep their default. Without `--config` all defaults apply. `configs/default.yml` lists every key with its default value and a comment: copy it for a new experiment (`cp configs/default.yml configs/my_experiment.yml`) and keep what you change. Unknown keys are an error, so a typo never goes unnoticed. For example, a lazily pruned search with Vina at level 1:

```yaml
level: 3
count: 50
level_scorers: {1: vina, 2: aizynthfinder, 3: lipinski}
prune_ratio: 0.5
workers: 4
checkpoint: true
vina: {gpu_threads: 4000}
```

## Configuration reference

Paths are relative to the folder you run from (the repo root). The defaults are those of `configs/default.yml`.

### Run

| Key | Default | What it does |
|---|---|---|
| `protein` | `ar` | Docking target. Needs `data/proteins/<protein>/<protein>_box.txt` and a receptor PDBQT (see `vina.receptor_files`). |
| `algorithm` | `nmcs` | `nmcs` (nested Monte Carlo search), `nrpa` (nested rollout policy adaptation) `gnrpa` (generalized NRPA with a state-dependent policy; keys in the `gnrpa` section, see `configs/default.yml`) or `puct` (tree search with a leaf evaluator and an optional policy/value network; sections `puct` and `net`). |
| `level` | 4 | Nesting depth. Higher is much more expensive: a level-N search runs many level-(N-1) searches. For NMCS it also sets how many per-level scorers there are. |
| `count` | 1000 | Molecules to generate (`compare_methods`: per preset). |
| `run` | 1 | Run number. It only labels the job (result and checkpoint names), so parallel SLURM array tasks (one config file each) don't collide. It does not seed the random generator. |
| `name` | the config file's name | Run name. `null` (the default) = the name of the YAML file (`campaign_smoke.yml` -> `campaign_smoke`). It replaces `{name}` in `paths.buffer_dir`, `paths.model_dir` and `campaign.state_dir`, so models, labelled buffers and logs of different configs never share a folder; copy a config to a new file name for a new experiment, or point `buffer_dir` to a shared folder on purpose. Letters, digits, `_`, `.`, `-` only. |
| `seed` | none | Seeds the random streams: `run_search` seeds Python's generator once at start, the campaign seeds every search (from the seed, the round and the search's index) and the acquisition. None = unseeded. |
| `checkpoint` | false | Save and resume progress (after SIGUSR1, every `checkpoint_interval` seconds, and after every finished molecule). Off: every start begins from scratch and writes nothing. |
| `checkpoint_interval` | 900 | Seconds between automatic mid-search checkpoints. |
| `max_consecutive_failures` | 50 | The run aborts after this many molecules in a row without a valid result (broken docking, synthesis or environment). |
| `failure_warning_interval` | 50 | A warning is logged every this many consecutive failures. |
| `ngrams_file` | `ngram_db_app_inv.json` | The n-gram statistics of the move heuristic, looked up in `paths.ngrams_dir` (`data/ngrams/`); an absolute path is used as it is. |
| `heuristic_weight` | 1.0 | Weight of the n-gram move heuristic in random playouts. 0 means uniform random moves. Larger values follow the n-gram statistics more strictly. |
| `timeout` | 0 (none) | Per-molecule time limit in seconds. It is checked between frames and batches, not inside a running pool batch. When it fires, the search returns its best result so far. |
| `search_depth` | 16 | Vina-GPU `--search_depth` (docking effort per ligand). It is part of the Vina cache key. |
| `workers` | `null` (CPU count) | Number of worker processes in the shared pool (see "Parallelism"). 1 turns the pool off and everything runs in the main process. With Vina as a level scorer, set it to what your GPU can take. |
| `persistent_cache` | false | Store successful Vina/AiZynthFinder/ASKCOS scores as JSONL files in `paths.score_cache_dir` and reuse them across processes, array tasks and runs. Delete the folder after changing the Vina or AiZynthFinder version or models. |

### NMCS keys (`algorithm: nmcs`)

| Key | Default | What it does |
|---|---|---|
| `level_scorers` | level 1: `lipinski`; other levels: same as the level below | A mapping `{level: scorer}`, e.g. `{1: vina, 3: lipinski}`. The scorer ranks the candidates of that level. `vina`: docking energy, lower is better. `aizynthfinder`: retrosynthesis score, lower is better. `askcos`: retrosynthesis through a self-hosted ASKCOS server, 0.0 = a route to buyables was found, 1.0 = none found (binary), lower is better. `lipinski`: Lipinskiness, higher is better, and it is cheap. `rf`: a random forest on Morgan fingerprints trained on measured ligands of the target (section `rf`), predicts the pChEMBL value, higher is better. `sa_score`: RDKit's synthetic accessibility score, 1 (easy) to 10 (hard), lower is better, and it is cheap. `qed`: RDKit's QED drug-likeness, 0 to 1, higher is better, cheap (it mostly tracks size: a soft size penalty). `product`: the product of several other scorers, each mapped to a factor between 0 and 1 (section `product`), higher is better. A level-1 candidate is a random playout to a finished molecule, which is then scored by the level-1 scorer. A failed score is never chosen. A level above `level` is an error. |
| `width` | 0 | Candidate moves examined per node. 0 means every legal move. W > 0 samples W moves with replacement. |
| `width_sampling` | `uniform` | How `width` > 0 picks its candidates. `uniform` draws W moves with replacement (repeats possible). `prior` draws up to W DISTINCT moves with probability proportional to `exp(heuristic_weight x log prior)` (the weights of the playouts, a Gumbel top-W draw); a node with at most W legal moves tries them all, so only wide nodes are sampled. |
| `prune_ratio` | off | Switches lazy pruning on. At level 2 and above, a candidate whose estimate is below `mean + (max - mean) * prune_ratio` is not searched deeper. It gets a single playout instead of a sub-search. The mean and max come from the estimates seen so far at that depth. 0 prunes below the mean, and 1 prunes everything not at the maximum. |
| `prune_playouts` | 1 | Needs `prune_ratio`. Number of playouts averaged into a candidate's estimate. 0 scores the unfinished molecule directly. |
| `prune_window` | 0 | Needs `prune_ratio`. How fast the mean forgets old estimates. 0 = plain mean of all estimates seen. S > 0 = moving average in which each new estimate has weight 1/(S+1), so recent estimates dominate (equal to the plain mean until S estimates were seen). Estimates are taken in the order they were observed, pooled over all nodes with the same scorer and depth. The maximum is never windowed. |
| `tie_break` | `none` | How candidates with equal scores are ordered. `none` keeps the first one. `lipinski` prefers the higher Lipinskiness. |
| `result` | `best-terminal` | Which molecule the search returns. `best-terminal` returns the best finished molecule seen anywhere, ranked by the top-level scorer. If the top-level scorer is vina, aizynthfinder or askcos, it is then evaluated on every finished molecule, which is expensive, and a warning is logged. `frame-best` returns what the top frame ends with and costs nothing extra. |
| `best_secondary_scorer` | the level-1 scorer | Only for `best-terminal`: the scorer that breaks ties between equal top-level scores. |
| `batch_size` | 256 | Molecules the search builds, then scores in one call of a batch-kind scorer (a learned model). Only changes speed, not results. |
| `harvest` | 0 (off) | Keeps the best N distinct terminal molecules each search sees (ranked by the top-level scorer), for the active-learning campaign; costs one top-scorer evaluation per terminal molecule. |
| `pool_estimates` | false | Opt-in. Runs all the pruning estimate playouts of a node's candidates, with their scoring, as one batch in the worker pool. Needs `prune_ratio` and `prune_playouts` of at least 1. |
| `parallel_level` | 0 (off) | Opt-in. At a level K+1 node, the level-K sub-search of every candidate that is not pruned runs in a worker process. K must be at least 1 and below `level`. Results are merged in candidate order. |

The final molecule is always docked with Vina and scored with Lipinskiness in `run_search`, whatever the level scorers are. If that docking fails, the molecule does not count (see `max_consecutive_failures`).

### NRPA keys (`algorithm: nrpa`)

| Key | Default | What it does |
|---|---|---|
| `scorer` | `vina` | The objective NRPA optimises (`vina`, `aizynthfinder`, `askcos`, `surrogate`, `sa_score`, `product` or `lipinski`). Lipinskiness breaks ties. |
| `nrpa_batch` | 1 | Opt-in. Runs B level-1 playouts at a time in the worker pool, all with the policy as it was at the start of the batch. The policy still adapts after every improvement. 1 is the original serial algorithm. It needs an expensive scorer and a pool. |
| `nrpa_iterations` | 100 | Iterations per nesting level. |
| `nrpa_max_molecule_calls` | 80000 | Playout budget of one search. |

### Sections

Each section is a mapping; name only the keys you change.

| Section | Keys (defaults in `configs/default.yml`) |
|---|---|
| `paths` | `result_dir`, `checkpoint_dir`, `score_cache_dir`, `proteins_dir`, `ngrams_dir`, `buffer_dir`, `model_dir`, `policy_dir` and `net_dir` (labelled molecules, surrogate versions, search-policy versions + replay cache, PUCT network versions + recorded samples; `{protein}` and `{name}` are replaced; default `data/buffers/{protein}/{name}`, `data/models/{protein}/{name}`, `data/policies/{protein}/{name}`, `data/nets/{protein}/{name}`). |
| `puct`, `net` | PUCT (`algorithm: puct`, `search/puct.py`): one tree per search, a simulation = select by `Q + c_puct x P x sqrt(N_parent) / (1 + N_child)` (virtual loss `batch` simulations at once), expand one node, value the new leaf = `(1 - value_mix)` x the leaf evaluator `puct.scorer` (usually a `product`, e.g. surrogate x SA x QED) on a rollout of the leaf + `value_mix` x the network's value, back up (`backup_max_weight` mixes mean and max; `fpu_reduction`, `root_noise`, `epsilon` as documented in `configs/default.yml`). `rollout`: `net` (the network's policy) / `prior` / `none` (the value head only). `net` (needs `generator: graph`, `puct.scorer: product`): AttentiveFP on the unfinished molecule, a bounded policy correction on top of the prior and one value head (`heads: single`) or one more per product component (`per_target`); the searches record their most visited nodes (`puct.record_nodes`) and the campaign trains a new version after every labelling stage (warm start). The oracle labels train only the leaf evaluator (the surrogate). Example: `configs/campaign_puct.yml`. `net.outcome: oracle` = ONE network for unfinished and finished molecules (no surrogate): the product's `net_label` factor is its own head for finished molecules, every episode records at most `puct.record_nodes` positions plus its finished state, and their value target is the ORACLE label of the episode's final molecule (labelled every round); The network starts untrained (no pre-training); `net.window_rounds`, `net.epochs` and `net.epoch_fraction` set how often an outcome is trained on (about `window_rounds x epochs x epoch_fraction x` its samples). Example: `configs/campaign_alphazero_single.yml`. |
| `policy` | The persistent search policy of the campaign (needs `algorithm: gnrpa`, `generator: graph`): `use`, `target` / `maximize` (the buffer column it learns from; null = the surrogate's; `product` = the search's own reward, i.e. the `product` section evaluated on the labelled molecules: the surrogate component is the label itself, `sa_score` / `qed` components their stored columns, so `oracle.use` must write them; needs `surrogate.baseline: none`), `kl_budget` (strength: mean KL in nats per decision between the stored policy and the prior), `l2`, `iterations`, `size_window` (the baseline of a molecule = the mean score of molecules within +- this many heavy atoms), `max_advantage`, `max_weight`, `holdout_fraction`, `min_molecules`, `fit` (`advantage` | `soft`), `tau`, `max_log_ratio` (the soft-target fit: importance-weighted fit to the target prior x exp(advantage / tau) with the sampling policy's log-probabilities from `algorithm: sample`; `kl_budget` only caps it), `model` (`tables` | `network`: with `algorithm: sample` and `fit: advantage` the policy can be the AttentiveFP policy network of the `net` section, sampled in lockstep, one network call per move step for all playouts of a chunk; `nodes` = decisions per molecule used by its fit; `configs/campaign_sample_net.yml`). `window_rounds`, `baseline` (`window` = the mean of the fitted molecules of the same size | `reference` = what the buffer's round-0 playouts reach at that size, a fixed target) and `baseline_min`. The searches record the moves that built their molecules into the buffer; after every labelling stage the three GNRPA tables are refitted from the buffer by advantage-weighted likelihood (`learning/policy_fit.py`) and stored as a new version; the next round's GNRPA searches start from it. Example: `configs/campaign_gnrpa.yml`. |
| `game` | Rules of the molecule game: `ngram_len`, `pruning_move_tr`, `min_ring_len`, `max_ring_len`, `unobserved_move_log_score`, `max_tokens` (token budget, 60), `ring_open_min_valence` (3), `max_open_rings` (2), `shortcuts_use_bond_table` (true). |
| `vina` | `gpu_bin`, `opencl_path` (locations of the Vina-GPU binary and its OpenCL files; the defaults are cluster paths), `gpu_threads` (`--thread` of Vina-GPU), `timeout`, `receptor_files` (protein -> receptor file; your entries are added to the built-in `ar` (PDB 2AM9), `her2` (3PP0) and `esr1` (2YJA) and ten variants such as `ar_t877a`, `ar_w741l`, `esr1_antagonist`, `esr1_y537s`, `her2_yvma` (see `data/proteins/CLAUDE.md`), prepared by `python -m preprocessing.prepare_receptors [--all]`). |
| `aizynthfinder` | `config_path`, `stock`, `policy`, `iteration_limit`, `max_transforms`, `time_limit`. |
| `askcos` | `url`, `expansion_time`, `max_depth`, `max_iterations`, `retro_model`, `http_margin`. The server is not part of this repo: deploy ASKCOS v2 separately and make sure the compute nodes can reach it. `expansion_time` is the main cost knob. |
| `surrogate` | A learned model of an oracle (scorer `surrogate`): `kind` (`rf` random forest on Morgan count fingerprints, `attentivefp` attention graph network, `chemberta` fine-tuned SMILES transformer; the networks need torch: `pip install -e .[neural]`), `target` (the buffer column it learns), `maximize` (null = read the direction from the column: GenScore, CNN affinity, pChEMBL higher; Uni-Dock / GNINA Vina-type affinity, SA score lower), `baseline` (`none` | `size`: learn the target minus what the prior's round-0 playouts score at that size, with `baseline_window` / `baseline_min`), `uncertainty_penalty` (reward = mean - penalty x std), `ensemble_size` (members of a network ensemble; the std is their spread), sub-sections `rf` (`n_estimators min_samples_leaf max_features radius n_bits`), `attentivefp` (`hidden_channels num_layers num_timesteps`) and `chemberta` (`pretrained max_length encoder_lr_factor`), both with the training keys `learning_rate weight_decay dropout batch_size epochs patience validation_fraction`, `device` (training: auto / cpu / cuda), `predict_device` and `predict_threads` (prediction inside a search; cuda: 0.6-2 ms per molecule, one CPU thread: 8-21 ms), `seed`, `fit_jobs`, `holdout_fraction` (share kept out of training to measure the model), `min_train`, `version` (null = the newest model when the scorer is built) and `training_files` (list of `{path, smiles_column, value_column}` imported into the buffer as `target` before each fit; `{protein}` allowed). Train with `python -m learning.trainer --config FILE` (labelled buffer in `paths.buffer_dir`, versions in `paths.model_dir`); the scorer stops with a clear error when no model exists. The model is ligand-based and only reliable close to its training molecules. |
| `oracle` | The trusted labellers of the active-learning campaign (`oracles/`). `use`: the kinds applied to every molecule: `unidock` (Uni-Dock alone), `unidock_genscore`, `gnina` (GNINA CNN), `gnina_genscore`, `unidock_cnn` / `unidock_genscore_cnn` (Uni-Dock poses rescored by GNINA's CNN, `oracle.gnina.rescore`, about 0.07 s per molecule: columns `unidock_cnn_affinity`, `unidock_cnn_score`, `unidock_cnn_variance`), `sa_score`, `qed` (at most one kind per engine, `unidock*` and `gnina*`). Shared keys: `batch_size`, `conformer_seed`, `prep_workers`, `timeout`, `work_dir`, `keep_files`. Sub-sections: `unidock` (`binary`, `search_mode` fast / balance / detail, `num_modes`, `seed`, `dock_batch_size` / `large_ligand_atoms` / `large_dock_batch_size`: Uni-Dock segfaults on batches made only of large ligands, so ligands with at least `large_ligand_atoms` heavy atoms go `large_dock_batch_size` per call), `gnina` (`binary`, `exhaustiveness`, `num_modes`, `seed`, `box_margin`, `cnn_scoring`, `cnn`, `pose_sort_order`, `dock_batch_size`, `cpu`; about 9-14 s per molecule here), `genscore` (`models`, `score_poses`, `python` / `repo`: the GenScore environment's interpreter and clone), `boltz2` (the audit tier, NOT for `use`: `binary`, `cache`, `msa` = the protein's alignment, whose first record is the query sequence, `recycling_steps`, `diffusion_samples`, `sampling_steps*`, `no_kernels`, `timeout`, `persistent` = one worker keeps the checkpoints loaded across calls instead of a new `boltz predict` process (saves the start-up), `worker_python`; about 70-90 s per molecule + 5 min of start-up per fresh process). Needs the protein's receptor, box and `<receptor>_pocket.pdb` (`python -m preprocessing.prepare_receptors`). Columns written: `unidock_affinity`; `genscore_<model>`, `genscore_mean` (and `genscore_best`); `gnina_cnn_affinity`, `gnina_cnn_score`, `gnina_cnn_variance`, `gnina_affinity`; `gnina_genscore_<model>`, `gnina_genscore_mean`; `sa_score`; Boltz-2 (audit tier): `boltz2_prob` (binder probability, higher = better), `boltz2_pic50` (higher = better). |
| `campaign` | The active-learning loop (`python -m main.run_campaign --config configs/campaign.yml`, see `campaign/CLAUDE.md`): `rounds`, `molecules_per_round` (independent NMCS searches scored by the surrogate; the top-level search keys configure them, `harvest` > 0 offers each search's best molecules as candidates), `generation_workers` (null = CPU count), `label_per_round` (`top` / `uncertain` / `random`: how many molecules the oracles label per round, by best predicted reward / largest ensemble spread / uniform), `bootstrap_molecules` (round 0: random playouts labelled to train the first model), `state_dir` (round files, `state.json` for resuming, `report.md`). `surrogate.target` must be a column an oracle writes. |
| `audit` | The campaign's second tier (stage `audit` between labelling and training; `oracle: null` = off, `boltz2`): a slow, better oracle relabels the `top` best molecules of each round by `surrogate.target` (no audit label yet) plus `random` more at random (the unbiased sample), from round `first_round`. In every fit (surrogate and persistent policy) those molecules train with the audit `column` (`boltz2_prob` or `boltz2_pic50`) mapped linearly from `column_range` onto `target_range` (the scale of the target, clipped) INSTEAD of their target value and weigh `weight` times as much (the forest's sample weights, the networks' loss, a factor on the advantage in the policy fit; the policy's held-out check counts every molecule once). The buffer keeps both labels. The surrogate and the policy must learn the same column. Report columns `audited`, `audit rho`, `audit: top` / `random`. Example: `configs/campaign_gnrpa_boltz.yml`. |
| `product` | `components`: a list, one mapping per factor: `scorer` (any scorer but `product`), `worst` and `best` (the raw scores that give factor 0 and factor 1, linear in between and clipped; they may be left out for `lipinski` (0 to 2), `aizynthfinder` and `askcos` (1 to 0) and `sa_score` (10 to 1); `rf` and `vina` need them, e.g. `{scorer: rf, worst: 5, best: 9}`), `weight` (exponent of the factor, default 1). `floor` (default 0): the smallest factor. With the pure product (floor 0) a molecule with one factor at its worst scores 0 whatever the others are, so for example every molecule AiZynthFinder cannot solve ties; a small floor keeps the other factors visible. One failed component (docking, route search) makes the whole score a failure, which is never selected. The components are scored one after the other and cached together, not one by one. `configs/product_nmcs.yml` is an example. |

### `compare_methods`

`--config configs/compare.yml` is a config file with one extra key, `presets`: the list of preset files to compare. Every other key of the file is shared by all presets (`count` = molecules per preset). A preset file holds the search settings (like `configs/nmcs.yml`) and may not set the process-wide keys (`paths`, `game`, `vina`, `aizynthfinder`, `askcos`, `ngrams_file`). Without `--config` the presets of `configs/` are compared with `count: 20`.

There are no environment variables any more: a SLURM array of runs uses one config file per task (each with its own `run`).

### Parallelism

All parallelism uses one process-wide pool of `workers` worker processes. The pool is created on first use and ends with the program. Workers load their own Vina and AiZynthFinder code, keep their own in-memory score cache, and ignore SIGUSR1.

- **Level-1 batches (NMCS, on by default).** At a level-1 node, all candidate playouts and their scoring are sent to the pool at once. This happens when the level-1 scorer, or a best-terminal scorer, is a `WORKER`-kind scorer (vina, aizynthfinder, askcos, rf). With all-lipinski scorers nothing is sent to the pool, because scoring is cheaper than the round-trip.
- **`pool_estimates`.** The same idea for the pruning estimates at levels 2 and above.
- **`parallel_level: K`.** Whole level-K sub-searches run side by side in workers. Each worker runs its sub-search serially.
- **`nrpa_batch: B`.** B level-1 playouts of NRPA at a time.

Pool tasks use their own random seeds, which the main process draws in candidate order. A seeded run is therefore reproducible, but it follows a different random stream from the same run with `workers: 1`. With the default pool size this already applies to level-1 batches whenever a level scorer is vina or aizynthfinder.

Needs at runtime (not installed by pip): `scrub.py`, `obabel`, `vina`, the Vina-GPU binary, an n-gram file in `data/ngrams/` (see `ngrams_file`), the AiZynthFinder models and stock in `data/aizynth/` (`uspto_model.onnx`, `uspto_templates.csv.gz`, `uspto_ringbreaker_*`, `zinc_stock.hdf5`; listed in `configs/aizynth_config.yml`). Documentation for developers: `CLAUDE.md` files in the repo root and each folder.
