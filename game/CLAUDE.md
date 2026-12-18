# game/

The TOKEN generator: the molecule-construction game written as SMILES tokens (`State`, `Move`, `MoveType` in `smiles_gen.py`; `rules.py` = vocabulary and bond table; `rings.py` = ring geometry). Pure game: no scoring, no RDKit / docking imports. **Status 2026-12-16: legacy.** It is the default of `Config.generator` and is pinned by the golden file, but every campaign uses the graph generator (`graphgame/`). The token game is sound and tested; nothing here is under development. The long design history (comparison with the Rust original and the cyanide port, diversity audit, defects fixed 2026-12-04/05) is in `docs/archive/2026-12-16_before_cleanup/game/CLAUDE.md`.

**No import side effect.** `configure(config)` installs the `game` section (`ngram_len pruning_move_tr min_ring_len max_ring_len unobserved_move_log_score max_tokens ring_open_min_valence max_open_rings shortcuts_use_bond_table`) as class attributes of `State` and loads the n-gram table `config.ngrams_path()` into `State.NGRAMS`; `search.base.setup_process` calls it in the main process and every pool worker. Until then `State` uses the defaults and an empty table (uniform moves); a missing n-gram file raises `FileNotFoundError`. Nothing of the rules is hard-coded: vocabulary and chemistry live in `rules.py`, everything else is a YAML key.

## API

`Move(atom, double_bond, triple_bond, open_branch, close_branch, ring, move_type)` (`MoveType` 0-15 index the 16-weight NRPA policy); `State.new()`, `clone()`, `play(move)` (in place; clone first), `terminal()` (= no legal move = complete molecule), `legal_moves()` (memoized, returns a copy), `move_log_priors()` (n-gram log-score per legal move, `None` = no information), `to_smiles()` (expands the shortcuts), `atom_counts() -> (C, N, O)`, `is_complete()`, `policy_codes(moves)` (GNRPA keys), module function `finishable(state)`. Data: `tokens` (starts `['C']`), `seq`, branch stacks, `open_cycles`, `closed_cycles`, flags `open_branch_asap`, `finish_asap`. Pickles drop memos.

## How legal moves are produced (`State._compute_legal_moves`)

1. **Rules** (`_rule_moves`, one method per category in `State.RULE_ORDER`: close ring, close branch, open branch, add atom, double bond, triple bond, open ring): valence, syntax, bond table, ring sizes, ring / branch bookkeeping. A category may be forced (a ring at its maximum length must close; the branch that must follow a ring opening) and then skips the pruning.
2. **Finishability** (`finishable`, exact depth-first search with the real rules in finish mode, memoized on `State._finish_key`; `ring_unclosable` ends branches whose open ring can no longer close): a rule move is kept only if the molecule can still be completed. By induction every reachable state is finishable, **so a state without legal moves is always a complete molecule: the generator has no dead ends** (`_finish_moves()` is the structural safety net).
3. **n-gram pruning**: moves with probability below `pruning_move_tr` are dropped (never all of them, never forced moves).

## Design choices (what it can and cannot produce)

- **Vocabulary:** C N O S F; shortcut tokens `U`=S(=O)(=O), `M`=S(=O), `L`=Cl, `W`=CF3; no Br/I/P, no charges, no stereo, no aromatic atoms (Kekule SMILES), bond orders 1-3. Valence caps C4 N3 O2 S2 F/Cl1 (U 6, M 4).
- **Bond table** (`rules.LEGAL_BONDS`, `bond_allowed`): checked when an atom is added and when a ring closes; **the shortcut atoms obey it** (`shortcuts_use_bond_table: true`, owner decision 2026-12-05: sulfonamides and sulfones become buildable, S-Cl / S-S / N-Cl / O-Cl bonds vanish; `false` reproduces the reference generators; sulfonate esters are not buildable).
- **Syntax:** bond symbols stand before an atom or ring digit, never before `)`, never twice; no `=(`; no empty branch.
- **Rings:** ring bodies are written as a branch; rings close last-opened-first; at most `max_open_rings` (2) open at once, digits 1-9 never reused. **Ring size is exact:** every closure forms a cycle of `min_ring_len`..`max_ring_len` (5..7) atoms measured as the shortest cycle through the closing bond (`State.ring_size`); a ring with `max_ring_len` atoms written since its digit is closed at once when legal (the reference generator's forced closure). Ring opening needs `ring_open_min_valence` (3) free valences (2 is refused: the finish-mode search can then run to its depth limit; owner decision, 3 stays).
- **Size:** more than `max_tokens` (60) tokens switches on finish mode, so the budget decides the size of most guided molecules (77 % hit it).
- **Heuristic:** n-gram log-probability (`ngram_len` 3, ring digits as `X`), ring-size prior when closing, `None` for an unseen context, -50 (`unobserved_move_log_score`) for a never-seen move after a seen context. A real probability 1.0 is kept as information (fix 11, owner decision to keep it: it costs diversity against the reference generator).
- Cost: 0.135 ms per move; irrelevant next to any real scorer.

## Verification and pinning

`tests/test_game_rules.py` checks every state reachable within 7 tokens and seeded walks against an independent reference parser (well-formed prefix, valence, no dead end, terminal = complete and RDKit-valid, finishable, ring sizes, bond whitelist, other ring limits and budgets). Bigger one-off surveys (1.6 million states exhaustive to 9 tokens, 5 million walk states over four n-gram files) found no violation; switching the lookahead off makes them fail. The move generation is pinned by the golden playouts: touch it only with the golden suite and `test_game_rules.py` green.

## Known issues / open

- A possible follow-up, not requested: `('O','S',1)` in the bond table (sulfonate esters).
- The Lipinski docstrings in `scoring/lipinski.py` say "9 sub-scores"; the code gives 7 (+2 optional ratio terms).
- The reference copies `SMILESgen.txt` (Rust original) and `SMILESgen_cyanide.txt` (Python port) are the owner's untracked files; no code uses them.
