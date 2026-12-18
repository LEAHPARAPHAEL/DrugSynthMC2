# evaluation/

Measuring a molecule generator against a reference set of drugs. Added 2026-12-05 as the first step of the data-driven generator project (see the root `CLAUDE.md` change log): the numbers decide whether a second generator is worth writing and give it a yardstick. Run from the repo root: `python -m evaluation.evaluate_generator [--config configs/evaluate.yml]` (the default config equals the file, tested). Reference set: `data/drugs/standardized.csv` from `python -m preprocessing.standardize`.

| File | What |
|---|---|
| `reach.py` | `can_build(smiles)`: can the RULES of `game.smiles_gen.State` build this molecule? |
| `distribution.py` | Descriptors, functional groups, KS distance, atom-neighbourhood plausibility, novelty (generator independent: RDKit molecules in, numbers out). |
| `evaluate_generator.py` | The driver, `EvaluateConfig`, the report. |
| `docking_audit/` | Audit of the Vina oracle for AR (box, redocking of crystal ligands, receptor comparison, DUD-E enrichment, generator molecules); see its CLAUDE.md. |
| `recall_graph.py` | Recall of the graph generator (`graphgame`) on several molecule sets restricted to the search's atoms, under two rule variants: `python -m evaluation.recall_graph` (`configs/recall_graph.yml`, outputs in `result/recall_graph/`); results in the root change log, 2026-12-09. |
| `rescoring/` | GNINA, GenScore and PIGNet2 on the HER2 binder / decoy benchmark (AUROC and speed next to Boltz-2 and Vina); see its CLAUDE.md. |
| `surrogate_offline.py` | Phase 2 of the active-learning plan (added 2026-12-10): `collect` labels random playouts and the harvest of independent cheap-scorer NMCS searches with the real oracles into a buffer (resumable), `evaluate` fits the models of `models` (rf | attentivefp | chemberta, in process like the campaign's) on part of it and judges them PROSPECTIVELY on held-out whole searches and held-out playouts against pass criteria fixed in the config; see below. |
| `top_check.py` | Independent check of the top molecules of finished campaign runs (2026-12-12): `python -m evaluation.top_check --config CFG --runs RUN... --top 10 [--skip-boltz]` takes the best N per run from its buffer by `surrogate.target`, runs AiZynthFinder at the config's limits and strict (200 iterations, 120 s) and Boltz-2 (the config's `oracle.boltz2`), writes `result/top_check/top_check.csv`. First use, nights 1 and 2 (top 10 each): AiZynthFinder solved 1 / 20 (strict 4 / 20), Boltz-2 probability 0.06-0.51, mean 0.27 in both runs (known HER2 binders 0.54, decoys 0.10); Boltz-2 failed on the 4 largest molecules (GPU memory). `--rank-config FILE` (2026-12-13) ranks by that config's `product` reward (`policy_components()`) instead of the label alone; buffer records are merged per molecule first. `--column COL` (2026-12-14, default `genscore_mean`) is the buffer column the top is taken by (e.g. `binding_consensus` for the consensus run). |
| `quality.py` | Tier 0 of the molecule-quality benchmark (no oracle): `python -m evaluation.quality --config configs/quality.yml`, see below. |

## Reachability (`reach.py`)

A constructive search on the REAL game, not a serialization of the molecule. At each step it takes only the legal moves that agree with the target (the atom written next must be a neighbour of the atom it attaches to, a ring digit must close onto a bonded atom, ...) and backtracks. It therefore finds whatever representation the game's conventions need (the ring body is always the branch forced after the opening digit, ring digits close last-opened-first, the first atom is a C, shortcut tokens U M L W write an atom with its terminal substituents, ...). Results: `built` (a legal sequence gives exactly the molecule; verified by replaying it in the tests), `terminal` (and it ends in a terminal state, which is the only way a playout can return it: a state with a free valence always has a legal move, so a molecule ending on a methyl or an OH is complete but never terminal), `reason`.

- The n-gram pruning must be off (`State.PRUNING_MOVE_TR < 0`, else `ValueError`): the question is what the rules allow. Note the ring-size prior `RING_SIZE_LOG_PROBS` of `State._prior` keeps only a ring closure when the n-gram table is empty and the pruning on, which is why an empty table is not "pruning off".
- Every Kekule form of an aromatic molecule is tried (`kekule_forms`, RDKit `ResonanceMolSupplier`), from every symmetry class of carbons as first atom (the game starts from C).
- Static reasons (no search, certain): charged atom, element outside C N O S F Cl, a bond missing from the bond table (only when `shortcuts_use_bond_table`), a ring smaller than `min_ring_len`, more than 9 ring closures.
- Pruning of the search (necessary conditions only, so exhaustion stays exact): an atom that left the stack can only still be bonded by ring digits it opened; the atom after an opening digit must be on a cycle; an open ring must be able to reach a closing partner from the branch the game forces after its digit; ring digits only for bonds on a cycle; symmetric continuations (automorphisms fixing everything written) are tried once.
- Cost control: restarts with growing node budgets over every (Kekule form, first atom) so a wrong start does not eat the budget; finishability is checked only for the moves that agree with the target (`_successors`; the game's own `legal_moves()` is used when no rule move can be finished). About 8000 nodes/s per process.
- `search-exhausted` = every sequence was tried (certain: not buildable); `search-limit` = budget out (undecided). **Undecided is large for molecules with 3+ fused rings** (30-40 % of drugs at 20 000 nodes), so "built" is a lower bound; the report prints the undecided share. Variants of the `game` settings are compared on the same molecules; with a finite budget two variants are not strictly monotonic.

## Distribution and novelty (`distribution.py`)

Generated molecules (playouts, n-gram pruning ON, heuristic weight 1.0 and 0.0) against the reference: descriptors (size, rings, logP, polarity, O:C, N:C, ring-size flags, 25 functional groups by SMARTS) with mean, p10/p50/p90 and the KS distance; the share of molecules with an atom neighbourhood (element, charge, H count, bonded neighbours with bond types, aromaticity perceived) that fewer than `environment_min_count` (3) reference molecules have, next to the same rate of the reference itself; novelty = highest Morgan (radius 2) Tanimoto similarity to the reference, next to the reference's own leave-one-out. Everything takes RDKit molecules, so a second generator is judged by the same functions.

## Files written (`output_dir`, default `result/evaluation/`)

`report.md` (also printed), `summary.json`, `reachability.csv` (variant, smiles, built, terminal, reason, nodes), `generated_w<weight>.csv` (smiles, tokens, hit_budget).

Tests: `tests/test_evaluation.py` (found sequences are replayed in the real game and must give the molecule; static reasons; the budget gives "undecided", never a wrong answer; the steroid needs 4 open rings; metrics; an end-to-end run).

## First full run (2026-12-05, seed 0, `configs/default.yml` game rules, `ngram_db_app_inv.json`)

800 reference molecules (of 9 348), node budget 100 000. Reachability (built = lower bound; terminal = a playout can end there):

| variant | built | terminal | undecided | static reason |
|---|---|---|---|---|
| rules as configured | 51.5 % | 39.0 % | 36.8 % | 11.8 % |
| + `max_tokens` 200 | 58.2 % | 41.9 % | 30.0 % | 11.8 % |
| + `max_open_rings` 4 | 61.4 % | 42.8 % | 26.9 % | 11.8 % |
| + rings 3-8 | 69.6 % | 46.9 % | 26.4 % | 4.0 % |

Static losses as configured: ring < 5 atoms 7.9 %, charged atom 2.5 %, single O-S bond 1.0 %. Generated (2000 playouts each): heavy atoms 31.7 vs 25.8 (reference), aromatic rings 0.15 vs 1.85 (14 % vs 84 % of molecules have one), rings 2.2 vs 3.1, rotatable bonds 10.5 vs 5.3; 7-rings in 31 % of molecules (reference 5 %), aryl halide 1.4 % vs 24 %, alkyl halide 36 % vs 10 %, secondary amine 76 % vs 39 %, ketone 35 % vs 11 %, aldehyde 13 % vs 0.8 %, N-N bond 19 % vs 3 %; 82.6 % end through the 60-token budget; 41.1 % of molecules have an atom neighbourhood seen in < 3 reference molecules (reference leave-one-out 1.3 %; most common `S(-C,-N)` with no oxygen, `C(-F,-F,=C)`); novelty max-Tanimoto mean 0.21 (reference 0.55). Uniform moves (weight 0.0): 87 % unseen neighbourhoods, 76 % unique, N:C 0.55, no aromatic rings. Files: `result/evaluation/`.

## Tier 0 of the quality benchmark (`quality.py`, `configs/quality.yml`; added 2026-12-07)

Judges the molecules a search returned WITHOUT any oracle; the oracle tiers (independent docking with a DUD-E gate, stricter AiZynthFinder, shortlist to stronger methods) are designed but not built. Input: `arms` (name + files; one file = one independent run; a search's `result/<job>.csv`, a CSV with a `smiles` column, or a SMILES list with ids such as DUD-E `.ism`; globs allowed). The reference sets (`references`: drugs, known AR ligands) are evaluated by the same code as `reference_runs` random draws of `sample_size` molecules, so every number has a yardstick; every run is cut to `sample_size` (default 100) because scaffold / cluster counts depend on the size.

Per run, on the RDKit-valid unique molecules: validity, uniqueness; novelty against each `novelty_against` set (mean nearest-neighbour Tanimoto, share below `novelty_similarity`, exact matches by InChIKey); internal diversity (1 - mean pairwise Tanimoto), Murcko scaffolds and Butina clusters per molecule; QED; PAINS and Brenk alert shares (+ the most frequent alert names); RDKit SA score and share <= `sa_max`; Lipinski and Veber pass shares; means of ten descriptors; and, as DIAGNOSTICS only (the goal is de novo molecules, not drug copies), the KS distance of those descriptors to the `distribution_reference` and the share of molecules with an atom neighbourhood that set has fewer than `environment_min_count` times (a reference draw is counted without its own contribution; a reference draw has no novelty against itself, `n/a`). Aggregation over the runs of an arm: mean + 95 % t-interval (3+ runs), range (2 runs), bare value (1 run: no interval, no claim); intervals are clipped to [0, 1] for shares. Output (`output_dir`, default `result/quality/`): `report.md`, `summary.json`, `runs.csv` (arm, run, metric, value), `molecules.csv` (one row per unique valid molecule with QED, SA, alerts, nearest-neighbour similarities, for later tiers). Needs no GPU and no oracle: 3 arms x 3 runs x 100 molecules plus the references take 19 s.

Tests: `tests/test_quality.py` (file formats, validity / uniqueness / known counts, alerts, reference self-novelty and leave-self-out, diversity ordering, interval rules, an end-to-end run, config == `configs/quality.yml`).

First look (2026-12-07; 3 runs x 100 molecules of the 2026-12-06 benchmark set, `result/surrogates/molecules.csv`; scratch config, not kept): the graph generator's molecules (`nmcs_l1` = level 1, Lipinskiness only; prior playouts) are indistinguishable from the drugs on the oracle-free gates: QED 0.58-0.59 (drugs 0.58), Brenk alert 0.41-0.47 (0.40), PAINS 0.01-0.02 (0.07), SA score 3.1-3.4 (3.1), valid and unique 100 %. They are novel: nearest-neighbour similarity to the drugs 0.29-0.32 (drug draws against AR ligands 0.41), no exact match to a drug or an AR ligand. The Lipinskiness search pushes towards aromatic, flat molecules: 2.9 aromatic rings (drugs 1.8, KS 0.38) and Fsp3 0.2 (drugs 0.4, KS 0.47); prior playouts are closer (1.6 / 0.5). Scaffolds per molecule are 0.99 for `nmcs_l1` (no repeats) against 0.89 for drugs. Reading: these gates do not separate the generator from drug-like chemistry, so they are filters (report them, exclude failing molecules), not discriminators between search methods; the arms will differ on the oracle tiers.

## Phase 2: offline test of the surrogate (`surrogate_offline.py`, `configs/surrogate_offline.yml`; added 2026-12-10)

`python -m evaluation.surrogate_offline collect --config configs/surrogate_offline.yml`, then `evaluate`. The tool config names a normal run config (`run_config`, example `configs/offline_her2.yml`: protein, the CHEAP scorers the searches use, `oracle`, `surrogate` settings of the tested models, `name`, `seed`); buffer, models and output are named after that run (`output_dir: result/surrogate_offline/{name}`).

- **Data (`collect`):** `playouts` random playouts (guided by the n-gram prior as in the run config) and the harvest of `searches` independent NMCS searches (`campaign.generate.run_search_groups`, like a campaign round but with a cheap scorer and no model), labelled with every oracle of `oracle.use` in chunks of `label_chunk`. Each buffer row's source is `round0:playout` or `round0:search<i>`, so the group of a molecule is known. Candidates are kept in `candidates.json`; a second start reuses them and labels only what is missing.
- **Test (`evaluate`):** prospective split: `test_fraction` of the searches are held out WHOLE (their molecules resemble each other), and the same share of the playouts (hash of the SMILES); models of `models` (`rf`, `mlp`, with the settings of the run config's `surrogate` section) are fitted on the rest for every column of `targets` (with its direction) and judged on both held-out sets: Spearman, Spearman with heavy atoms removed (rank-linear residuals), share of the true top `top_fraction` found in the predicted top (chance = `top_fraction`), RMSE; a baseline that predicts with heavy-atom count alone (sign picked on the training molecules); a learning curve (`curve` training sizes). **Pass criteria** (`criteria`, in the config so they are fixed before the data are looked at; judged on the held-out SEARCH molecules): Spearman, size-removed Spearman, top overlap, and a margin over the size baseline; the report prints PASS / FAIL with the failing criteria. Defaults (proposal, owner to confirm): 0.5 / 0.3 / 0.4 / 0.1. Context: the oracle's own test-retest Spearman is about 0.90 (GPU docking noise), so no model can score above that.
- Not part of this tool: the check of about 30 molecules against Boltz-2 (plan, Phase 2; needs the Boltz-2 environment, `evaluation/surrogates/boltz2.py`), uncertainty calibration, a graph network.
- Tests: `tests/test_surrogate_offline.py` (statistics, verdict, split, config == yml, collect + evaluate with a fake oracle and resume). Not run for real yet (needs about 5 000 labelled molecules: 1-2 GPU hours).

### First real run (2026-12-10, HER2 / 3PP0, `configs/offline_her2.yml`, outputs `result/surrogate_offline/offline_her2/`, buffer `data/buffers/her2/offline_her2/`)

6 962 candidates (2 500 playouts, 4 462 distinct molecules from 250 searches: level 2, width 8, `harvest` 20, cheap product of lipinski and SA score, 120 s timeout hit by every search, 62 min on 8 workers), labelled by Uni-Dock + GenScore and the SA oracle in 2 h 30 min (about 1.3 s per molecule; 3 label failures); 6 959 molecules with both columns. Split: 5 568 train, 869 molecules of 50 held-out searches, 522 held-out playouts. Spearman on held-out searches (size-only baseline in brackets; size removed in braces; top-10 % overlap, chance 0.10):

| target | model | Spearman | size removed | top overlap | learning curve (250 .. 5 568 train) |
|---|---|---|---|---|---|
| `genscore_mean` | rf | +0.68 (+0.69) | +0.19 | 0.17 (0.23) | +0.67 .. +0.69, flat |
| `genscore_mean` | mlp | +0.69 (+0.69) | +0.30 | 0.27 (0.23) | +0.56 .. +0.70, still rising |
| `unidock_affinity` | rf | +0.59 (+0.53) | +0.34 | 0.20 (0.12) | +0.59 .. +0.58, flat |
| `unidock_affinity` | mlp | +0.59 (+0.53) | +0.42 | 0.35 (0.12) | +0.59 .. +0.60, flat |

Held-out playouts: genscore_mean 0.58 / 0.56 (rf / mlp; size only 0.55), unidock_affinity 0.58 / 0.58 (size only 0.10). Criteria verdict (0.5 / 0.3 / 0.4 / 0.1, a proposal): every row FAILS; the genscore rf fails three criteria, the mlp two (top overlap, margin over the size baseline), unidock_affinity fails top overlap and the margin.

Reading (single split, no intervals; the 869 held-out molecules come from 50 searches, so the effective n is smaller than it looks): for `genscore_mean` the models rank the held-out searches no better than heavy-atom count alone (0.68-0.69 against 0.69); what they add beyond size is modest (size-removed 0.19-0.30) and the random forest gains nothing from 250 to 5 568 molecules. For the Uni-Dock affinity they beat the size baseline by 0.06 in Spearman and by more on the molecules where size says nothing (playouts: 0.58 against 0.10) and the mlp finds a third of the true top 10 %. The oracle's own test-retest Spearman is about 0.90, so the models are far from the noise ceiling. Not examined: variation across seeds / splits, uncertainty calibration, other targets or features, the Boltz-2 check.

### Larger networks on the same split (2026-12-10)

**Update (same day, after the tools below were folded into the campaign):** `evaluation/surrogate_nets.py` and the `export` / `score` actions of `surrogate_offline` are GONE. AttentiveFP and ChemBERTa are now surrogate kinds of `learning/` (`surrogate.kind`, `learning/neural.py`; the sklearn `mlp` kind and the 6.8 M-parameter torch MLP were dropped), so `surrogate_offline evaluate` runs them in process on the same split (`models: [rf, attentivefp, chemberta]`). The results below were made with the standalone script (one hyper-parameter setting per model, 3 members trained separately from different seeds, both targets learned together as multi-task); the in-campaign models learn ONE target per model and are an ensemble of `ensemble_size` members, so the numbers are close but not identical to what the new code gives.

`export` writes `dataset.csv` (the exact split), `evaluation/surrogate_nets.py` (standalone, torch; env-genscore for `mlp` / `gnn`, env-balm for `chemberta`) trains on the `train` rows only (10 % of them, by SMILES hash, pick the epoch; both targets learned together, standardised, Smooth-L1 loss, AdamW) and writes predictions, `score --name NAME --predictions pred_s0.csv pred_s1.csv pred_s2.csv` judges them with the metrics above. 3 seeds each (training seed only: the split is fixed), no hyper-parameter search (one setting per model, chosen before looking). Models: `mlp` 6.8 M parameters (2048-1024-512, dropout 0.2, log1p Morgan counts); `gnn` AttentiveFP from scratch, 2.4 M parameters (256 channels, 4 attentive layers, attention readout, 9 + 3 one-hot atom / bond features); `chemberta` DeepChem/ChemBERTa-77M-MTR fine-tuned, 3.4 M parameters (the pretrained SMILES transformer that is cached; a deeper / wider transformer trained from scratch on 5 568 molecules was NOT tried). Held-out searches (869 molecules), three seeds, size-only baseline and the earlier rf / sklearn mlp for reference; training takes 10 s (mlp), 50 s (chemberta), 80-100 s (gnn) on the 4060:

| target | model | Spearman | size removed | top-10 % overlap |
|---|---|---|---|---|
| `unidock_affinity` | size only | +0.53 | - | 0.12 |
| | rf / sklearn mlp | +0.59 / +0.59 | +0.34 / +0.42 | 0.20 / 0.35 |
| | torch mlp (big) | +0.58 .. +0.63 | +0.46 .. +0.48 | 0.40 .. 0.48 |
| | **gnn (AttentiveFP)** | **+0.71 .. +0.72** | **+0.58 .. +0.59** | **0.42 .. 0.45** |
| | chemberta | +0.67 .. +0.68 | +0.53 .. +0.54 | 0.36 .. 0.42 |
| `genscore_mean` | size only | +0.69 | - | 0.23 |
| | rf / sklearn mlp | +0.68 / +0.69 | +0.19 / +0.30 | 0.17 / 0.27 |
| | torch mlp (big) | +0.66 .. +0.68 | +0.27 .. +0.34 | 0.22 .. 0.31 |
| | gnn | +0.69 .. +0.71 | +0.24 .. +0.28 | 0.15 .. 0.22 |
| | chemberta | +0.69 .. +0.70 | +0.28 .. +0.33 | 0.19 .. 0.20 |

Held-out playouts (size alone: 0.55 for genscore, 0.10 for the affinity): gnn 0.63 / 0.70-0.72, chemberta 0.56-0.57 / 0.64-0.66, big mlp 0.50-0.51 / 0.49-0.56. Verdict against the proposed criteria on the held-out searches: `unidock_affinity` gnn PASS in 3 of 3 seeds (Spearman 0.72, size removed 0.58, top overlap 0.42-0.45, margin +0.19 over the size baseline); `genscore_mean` FAIL for every network (no gain over heavy-atom count on searches).

Reading: a graph network with attention clearly improves the prediction of the Uni-Dock (Vina-type) affinity (+0.12 Spearman and about +0.25 size-removed over the fingerprint models, and a third to a half of the true top 10 % found), and the pretrained transformer also helps (+0.09); the same networks do NOT improve the prediction of `genscore_mean` on held-out searches, where every model stays at the size baseline (0.69), although the graph network is better on held-out playouts (0.63 against 0.55). Caveats: one split (the 869 molecules come from 50 searches), three training seeds that only show the training noise (0.01-0.03), no tuning of any model (a tuned one may be better), the early-stopping set is part of the training molecules, nothing about uncertainty or about how a search behaves when it optimises such a model (a search finds the model's errors). Why GenScore resists is not established (it is itself a learned, pose-dependent scorer; its oracle test-retest is about 0.90, so noise alone does not explain it).
