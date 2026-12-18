# utils/

(From `tools/`, split on 2026-12-04.) Small helpers that depend only on `settings.config` (never on `game/`, `search/`, `scoring/`).

| File | Purpose |
|---|---|
| `sampling.py` | `softmax_choice(weights, rng=random)`: index drawn from a softmax over log-weights (max subtracted first). |
| `result_writer.py` | (was `io/result_writer.py`, `io/` removed 2026-12-04: the name clashes with the standard library) `writeline(line, name)` appends to `<paths.result_dir>/<name>.csv` (default `result/`); one line-buffered append handle per file, closed at exit (`close_all()` for tests); safe for several processes appending. |
| `smiles_utils.py` | `get_valid_smiles(state)`: canonical RDKit SMILES of a terminal state, or `None`. |

The checkpoint helpers that used to live here are now `search/checkpoint.py`.

## Gotchas
- `RunState`'s JSON checkpoint (main/run_search) is unversioned; search pickles carry `CHECKPOINT_VERSION` (2) and a config fingerprint. Unpickling is only safe for files you wrote yourself.
- `run_search.resolve_job_name` keeps the job name (and so the date) stable across restarts via a `.job` pointer file in `checkpoint/`.
