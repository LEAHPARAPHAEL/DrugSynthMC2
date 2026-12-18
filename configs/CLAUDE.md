# configs/

**Which config to start from (2026-12-16):** `campaign_sample_net4.yml` (network policy, batch sampling, the best-documented current campaign), `campaign_sample_tables5.yml` (tables policy), `campaign_sample_gnrpa*.yml` / `campaign_sample_nmcs.yml` (stateless baselines), `campaign_sample_gnrpa_vq.yml` (cleaned reward with the strict SA gate and Vina-type term, run B), `campaign_sample_gnrpa_bz.yml` (run B whose surrogate learns Boltz-2 probabilities, reduced setting, no alignment; 2026-12-17, `EXPERIMENTS.md` 3.29), `campaign_sample_gnrpa_g.yml` (run B with the label GenScore alone, 2026-12-17: no gain over run B, `EXPERIMENTS.md` 3.28), `her2_rf*.yml` (forest-guided GNRPA analysis). Older `campaign_gnrpa_night*.yml`, `campaign_alphazero*.yml`, `campaign_puct.yml`, `campaign_attentivefp.yml`, `campaign_graph.yml` document earlier experiments and are kept for reproducibility. `default.yml` lists every key.

**Run configs** (`--config`, the only command-line option of `main.run_search` / `main.compare_methods`; a path or the name of a file here: `--config nmcs`). A file names only the keys it changes, the rest keeps the default; unknown keys (also inside sections) raise `ValueError`. Every key, with its default and a comment, is in `default.yml` (equal to `Config()`, tested): copy it for a new experiment. Rewritten 2026-12-04 (all former command-line flags and `DSMC_*` env vars are keys now; `search_depth` stays top-level, `--level1..N` is `level_scorers: {1: vina, ...}`).

| File | Purpose |
|---|---|
| `default.yml` | Reference of every key with its default value (protein ar, level 4, nmcs; all levels lipinski). |
| `deep_search.yml` | `level: 6`, `search_depth: 32`. |
| `nmcs.yml` | Preset = old revNMCS: level 1-3 `aizynthfinder`, level 4 `lipinski`, `result best-terminal`, `tie_break none`. |
| `lazy_nmcs.yml` | Preset = old lazy NMCS: all levels `aizynthfinder`, `prune_ratio 0.5`, `tie_break lipinski`, `result frame-best`. |
| `nrpa.yml` | Preset = NRPA with `scorer: vina`. |
| `campaign_gnrpa.yml` | The closed loop (2026-12-11): GNRPA searches on the graph generator starting from a persistent policy, scored by surrogate x SA x Lipinskiness^0.5, labelled by Uni-Dock + GenScore, surrogate and policy refitted every round (HER2). |
| `campaign_gnrpa_night.yml`, `campaign_gnrpa_night2.yml` | The two overnight runs of 2026-12-12 (50 rounds as a hard limit, also wrapped in `timeout 15300`): the first = `campaign_gnrpa_boltz.yml` without the audit (rf surrogate on `genscore_mean`, reward surrogate x SA x Lipinskiness^0.5); the second = AttentiveFP surrogate on `genscore_mean` minus the size baseline (`surrogate.baseline: size`), reward surrogate x SA only (bounds -10 / +15 on the residual scale), GPU prediction in the workers. |
| `campaign_gnrpa_night3.yml` | Third overnight run (2026-12-13): night 2 with reward surrogate x SA x QED, the surrogate on the RAW `genscore_mean` (no size baseline; bounds 10 / 80), `policy.target: product` (the policy learns the same reward from the labels and the stored `sa_score` / `qed` columns) and `policy.kl_budget: 0.6` (night 2: 0.15); `oracle.use` adds `qed`. |
| `gnrpa.yml` | GNRPA (2026-12-11) on the graph generator, level 2, `product` of SA score and Lipinskiness^0.5, 20 iterations, harvest 20. |
| `lazy_nmcs_sweep.yml` | One lazy-NMCS sweep point (ratio 0.7, 2 playouts, window 3). |
| `graph_nmcs.yml` | NMCS on the graph generator (`generator: graph`, level 2, 10 molecules); the first start fits and caches the model and prior in `data/graph/`. |
| `product_nmcs.yml` | NMCS on the graph generator, level 2: level 1 Lipinskiness, level 2 a `product` of `rf` (pChEMBL 5 -> 0, 9 -> 1), `sa_score` and `lipinski`^0.5; `floor` 0.01. Needs `data/rf/ar_ligands.csv`. |
| `campaign_attentivefp.yml`, `campaign_graph.yml` | Active-learning campaigns on HER2 with an AttentiveFP surrogate: the token generator (5 rounds) and the graph generator (`graph.max_mol_weight: 600`, `width_sampling: prior`, 20 rounds, to be interrupted); see the root `CLAUDE.md`, 2026-12-10 / 2026-12-11. |
| `compare.yml` | Config of `main.compare_methods`: `count` (per preset) and `presets` (list of files); other keys are shared by all presets. A preset may not set the process-wide keys (`paths`, `game`, `graph`, `generator`, `vina`, `aizynthfinder`, `askcos`, `ngrams_file`). |

**Tool configs** (not run configs): `evaluate.yml` - config of `python -m evaluation.evaluate_generator` (reference file, generator config under test, reachability budget and `game` variants, playout counts; see `evaluation/CLAUDE.md`); `standardize.yml` - config of `python -m preprocessing.standardize` (input CSVs, allowed elements and charged groups, size window, output paths; see `preprocessing/CLAUDE.md`); `aizynth_config.yml` - AiZynthFinder config (`uspto` + `ringbreaker` expansion policies and the `zinc` stock, files in `data/aizynth/`; no filter policy, see the file's header). AiZynthFinder uses the paths as written, relative to the cwd (checked in the 4.4.1 source: `Configuration.from_file` does no resolution), so run from the repo root. Its path is the key `aizynthfinder.config_path`.

Notes: run from the repo root (`python -m main.run_search --config configs/x.yml`); all paths are relative to it. Default protein is `ar`. No env vars: a SLURM array uses one config file per task (set `run:` in each).

`quality.yml`: tool config of `python -m evaluation.quality` (Tier 0 of the molecule-quality benchmark; every key with its default, tested; `arms` lists the runs to judge). Not a run config.

`evaluate_graph.yml`: tool config of `python -m evaluation.evaluate_graph` (reachability of the reference drugs for the graph generator, several rule variants; every key with its default, tested). Not a run config.

`campaign_sample_net4.yml`: the night run of the sample campaign (2026-12-15): network policy with window and warm start, surrogate with window 5, warm start, bagged members (0.7), 700 labels per round, 40 rounds.

`campaign_sample_net5.yml`: net4 with `policy.window_rounds: 5` (was 3) and 20 rounds (2026-12-15), to test the policy stall of net4 rounds 3-6.

`campaign_sample_net6.yml`: net5 with `policy.baseline: reference` (advantage against the round-0 playouts, a fixed target), 8 rounds (2026-12-15).

`campaign_sample_tables5.yml`: net5 with `policy.model: tables` (the GNRPA tables) and 8 rounds: the baseline of the network policy on the same pipeline (2026-12-15).

`campaign_sample_gnrpa.yml`: pure GNRPA (level 2, 10 iterations, 160 searches of 100 playouts per round) with in-search adaptation and NO persistent policy, on the pipeline of net5 / tables5 (2026-12-15; run to round 20): is the persistent policy the problem?

`campaign_sample_nmcs.yml`: NMCS (level 2, width 2 by prior, 8 searches per round, harvest 250) on the pipeline of gnrpa / net4 / tables5: the third base algorithm of the comparison (2026-12-15).
