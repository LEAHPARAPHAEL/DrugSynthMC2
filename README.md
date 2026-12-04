# DrugSynthMC2

DrugSynthMC is a computational drug discovery tool that uses Monte Carlo search to generate small molecules. It combines SMILES-based molecular generation with molecular docking (AutoDock Vina / Vina-GPU) and retrosynthesis assessment (AiZynthFinder) to explore potential drug candidates.

The code was revised by Rae Khan.

## Usage

```bash
pip install -e .            # installs the dependencies only; run every command from the repo root
# Nested Monte Carlo search, one scorer per level (--level = depth, --level1..N = scorer of single levels):
python -m main.run_search --protein ar --algorithm nmcs --level 3 \
    --level1 vina --level2 aizynthfinder --level3 lipinski --checkpoint
# Level 1 defaults to lipinski; an unnamed level uses the scorer of the level below.
# Scorers: vina, aizynthfinder, askcos, lipinski.
python -m main.run_search --config configs/lazy_nmcs.yml     # NMCS with lazy pruning (--prune-ratio ...)
python -m main.run_search --algorithm nrpa --scorer vina     # Nested Rollout Policy Adaptation
python -m main.run_search --persistent-cache ...                # share scores between processes/runs (score_cache/)
python -m main.compare_methods --count 5                     # compare the presets in configs/
python -m pytest tests                                       # tests (pip install -e .[test])
```

## Command-line reference

Every flag is optional. Precedence: built-in default < `--config` YAML < command line. Unknown flags are an error. `--levelK` with K greater than `--level` is an error. Flags for the other algorithm are an error too (for example `--width` with `--algorithm nrpa`).

### Flags for every algorithm

| Flag | Default | What it does |
|---|---|---|
| `--config FILE` | none | YAML file with any of the values below (the presets in `configs/`). Flags on the command line override it. |
| `--protein NAME` | `ar` | Docking target. Needs `data/proteins/<protein>/<protein>_box.txt` and a receptor PDBQT (see `constants.RECEPTOR_FILES`). |
| `--algorithm {nmcs,nrpa}` | `nmcs` | Search algorithm: nested Monte Carlo search or nested rollout policy adaptation. |
| `--level N` | 4 | Nesting depth. Higher is much more expensive: a level-N search runs many level-(N-1) searches. For NMCS it also sets how many per-level scorers there are. |
| `--run N` | `$DSMC_RUN`, else 1 | Run number. It only labels the job (result and checkpoint names), so parallel SLURM array tasks don't collide. It does not seed the random generator. |
| `--search-depth N` | 16 | Vina-GPU `--search_depth` (docking effort per ligand). It is part of the Vina cache key. |
| `--heuristic-weight W` | 1.0 | Weight of the n-gram move heuristic in random playouts. 0 means uniform random moves. Larger values follow the n-gram statistics more strictly. |
| `--workers N` | the CPU count | Number of worker processes in the shared pool (see "Parallelism"). 1 turns the pool off and everything runs in the main process. With Vina as a level scorer, set it to what your GPU can take. |
| `--timeout SECONDS` | 0 (none) | Per-molecule time limit. It is checked between frames and batches, not inside a running pool batch. When it fires, the search returns its best result so far. |
| `--persistent-cache` / `--no-persistent-cache` | off | Store successful Vina/AiZynthFinder scores as JSONL files in `score_cache/` (`$DSMC_SCORE_CACHE_DIR`) and reuse them across processes, array tasks and runs. Delete the folder after changing the Vina or AiZynthFinder version or models. |

`run_search` only: `--checkpoint` saves and resumes progress (after SIGUSR1 or every `DSMC_CHECKPOINT_INTERVAL` seconds, and after every finished molecule). Without it every start begins from scratch and writes nothing.
`compare_methods` only: `--presets a.yml b.yml ...` (default: the presets in `configs/`) and `--count N` (molecules per preset).

### NMCS flags (`--algorithm nmcs`)

| Flag | Default | What it does |
|---|---|---|
| `--level1 ... --level8 SCORER` | level 1: `lipinski`; other levels: same as the level below | The scorer that ranks the candidates of that level. `vina`: docking energy, lower is better. `aizynthfinder`: retrosynthesis score, lower is better. `askcos`: retrosynthesis through a self-hosted ASKCOS server, 0.0 = a route to buyables was found, 1.0 = none found (binary), lower is better. `lipinski`: Lipinskiness, higher is better, and it is cheap. A level-1 candidate is a random playout to a finished molecule, which is then scored by the level-1 scorer. A failed score is never chosen. |
| `--width W` | 0 | Candidate moves examined per node. 0 means every legal move. W > 0 samples W moves with replacement. |
| `--prune-ratio R` | off | Switches lazy pruning on. At level 2 and above, a candidate whose estimate is below `mean + (max - mean) * R` is not searched deeper. It gets a single playout instead of a sub-search. The mean and max come from the estimates seen so far at that depth. R = 0 prunes below the mean, and R = 1 prunes everything not at the maximum. |
| `--prune-playouts P` | 1 | Needs `--prune-ratio`. Number of playouts averaged into a candidate's estimate. 0 scores the unfinished molecule directly. |
| `--prune-window S` | 0 | Needs `--prune-ratio`. How fast the mean forgets old estimates. 0 = plain mean of all estimates seen. S > 0 = moving average in which each new estimate has weight 1/(S+1), so recent estimates dominate (equal to the plain mean until S estimates were seen). Estimates are taken in the order they were observed, pooled over all nodes with the same scorer and depth. The maximum is never windowed. |
| `--tie-break {none,lipinski}` | `none` | How candidates with equal scores are ordered. `none` keeps the first one. `lipinski` prefers the higher Lipinskiness. |
| `--result {best-terminal,frame-best}` | `best-terminal` | Which molecule the search returns. `best-terminal` returns the best finished molecule seen anywhere, ranked by the top-level scorer. If the top-level scorer is vina or aizynthfinder, it is then evaluated on every finished molecule, which is expensive, and a warning is logged. `frame-best` returns what the top frame ends with and costs nothing extra. |
| `--best-secondary-scorer SCORER` | the level-1 scorer | Only for `best-terminal`: the scorer that breaks ties between equal top-level scores. |
| `--pool-estimates` / `--no-pool-estimates` | off | Opt-in. Runs all the pruning estimate playouts of a node's candidates, with their scoring, as one batch in the worker pool. Needs `--prune-ratio` and `--prune-playouts` of at least 1. |
| `--parallel-level K` | 0 (off) | Opt-in. At a level K+1 node, the level-K sub-search of every candidate that is not pruned runs in a worker process. K must be at least 1 and below `--level`. Results are merged in candidate order. |

The final molecule is always docked with Vina and scored with Lipinskiness in `run_search`, whatever the level scorers are. If that docking fails, the molecule does not count (50 failures in a row abort the run).

### NRPA flags (`--algorithm nrpa`)

| Flag | Default | What it does |
|---|---|---|
| `--scorer SCORER` | `vina` | The objective NRPA optimises (`vina`, `aizynthfinder` or `lipinski`). Lipinskiness breaks ties. |
| `--nrpa-batch B` | 1 | Opt-in. Runs B level-1 playouts at a time in the worker pool, all with the policy as it was at the start of the batch. The policy still adapts after every improvement. 1 is the original serial algorithm. It needs an expensive scorer and a pool. |

### Environment variables

| Variable | Default | What it does |
|---|---|---|
| `DSMC_RUN` | 1 | Default of `--run`. |
| `DSMC_SCORE_CACHE_DIR` | `score_cache` | Folder of `--persistent-cache`. |
| `DSMC_CHECKPOINT_INTERVAL` | 900 | Seconds between automatic checkpoints. |
| `DSMC_NMCS_CHECKPOINT_DIR` | `checkpoint` | Folder of the checkpoint files. |
| `DSMC_VINA_THREADS` | 8000 | `--thread` passed to Vina-GPU. |
| `DSMC_VINA_GPU_BIN`, `DSMC_VINA_OPENCL_PATH` | cluster paths | Locations of the Vina-GPU binary and its OpenCL files. |
| `DSMC_ASKCOS_URL`, `_EXPANSION_TIME`, `_MAX_DEPTH`, `_MAX_ITERATIONS`, `_RETRO_MODEL` | `http://localhost:9100`, 5 s, 6, 500, `reaxys` | ASKCOS server and its tree-search budget per molecule (the `expansion_time` is the main cost knob). The server is not part of this repo: deploy ASKCOS v2 separately and make sure the compute nodes can reach it. |
| `DSMC_AIZYNTH_CONFIG`, `_STOCK`, `_POLICY`, `_ITERATION_LIMIT`, `_MAX_TRANSFORMS`, `_TIME_LIMIT` | `configs/aizynth_config.yml`, `zinc`, `uspto`, 25, 3, 10 s | AiZynthFinder settings. |

### Parallelism

All parallelism uses one process-wide pool of `--workers` worker processes. The pool is created on first use and ends with the program. Workers load their own Vina and AiZynthFinder code, keep their own in-memory score cache, and ignore SIGUSR1.

- **Level-1 batches (NMCS, on by default).** At a level-1 node, all candidate playouts and their scoring are sent to the pool at once. This happens when the level-1 scorer, or a best-terminal scorer, is vina or aizynthfinder. With all-lipinski scorers nothing is sent to the pool, because scoring is cheaper than the round-trip.
- **`--pool-estimates`.** The same idea for the pruning estimates at levels 2 and above.
- **`--parallel-level K`.** Whole level-K sub-searches run side by side in workers. Each worker runs its sub-search serially.
- **`--nrpa-batch B`.** B level-1 playouts of NRPA at a time.

Pool tasks use their own random seeds, which the main process draws in candidate order. A seeded run is therefore reproducible, but it follows a different random stream from the same run with `--workers 1`. With the default pool size this already applies to level-1 batches whenever a level scorer is vina or aizynthfinder.

Needs at runtime (not installed by pip): `scrub.py`, `obabel`, `vina`, the Vina-GPU binary, `ngrams/ngram_db_app_inv.json`, `aizynth_data/`. Documentation for developers: `CLAUDE.md` files in the repo root and each folder.
