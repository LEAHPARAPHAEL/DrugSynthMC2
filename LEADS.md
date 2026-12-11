# Open leads

Ideas that are not done, with the evidence that exists today. One entry per lead: why, what is known, the cheapest test. Add the date when an entry changes. (`ROADMAP.md` is the owner's list of finished work; the change log in `CLAUDE.md` records code changes.)

## 1. Learned move policy for the playouts (NMCS)  - proposed 2026-12-10, owner likes it

- **Why:** the only learned guidance of the searches is a value of finished molecules (the surrogate). The move prior of the playouts is still the n-gram table from a drug library (`heuristic_weight`), and `pruning_move_tr` 0.001 removes moves by the same table.
- **Idea:** train a policy on the move sequences of the best labelled molecules (the campaign buffer already has thousands of oracle labels), and use it instead of, or as a correction on top of, the n-gram prior in the playouts. NRPA (`search/nrpa.py`) already adapts a 16-weight policy online and is the closest existing code.
- **Cheapest test:** same NMCS and surrogate, n-gram prior vs learned prior, equal playouts; compare the oracle score of the random slice per round (see lead 6).
- **Open:** policy form (logit correction on top of the n-gram prior is the smallest model), training target (top-k molecules vs reward-weighted), diversity (a policy fitted to the best molecules is mode-seeking).

## 2. PUCT with the oracle as the leaf evaluation  - discussed 2026-12-10, not started

- **Idea:** replace NMCS by PUCT; every simulation ends in a real Uni-Dock + GenScore evaluation of a rollout-completed molecule; the policy is learned from visit counts. No value network, so no second learned approximator in the loop (see lead 3).
- **Numbers (measured / derived):** NMCS level 2 at `width: 0` needs about 17 000 playouts per molecule (width 8: 55 000, measured on one search); a node has 4.1 legal moves on average (median 4, p10-p90 1-8). The oracle costs 1.2-1.7 s per molecule in the campaign (1.1-1.6 s of it Uni-Dock; large ligands are docked 3 per call because of the crash workaround, `oracles/CLAUDE.md`), about 0.26-0.54 s per ligand in large batches of smaller molecules. So 250 molecules x 100 simulations = 25 000 oracle calls = about 3.5-10 h (0.5-1.5 s per call); x 50 simulations = 12 500 calls = about 2-5 h; the campaign makes 250 labelled molecules per round in 25-33 min.
- **Batching:** one leaf per tree per round across 32-64 independent trees (virtual loss only as a small within-tree batch of 2-4): with about 4 children per node and a few hundred simulations in total, a large virtual-loss batch leaves the tree with a handful of feedback steps.
- **Backups:** single-player optimisation, so max or top-k backups, Q normalised before it is mixed with the prior term.
- **Caveat found in the discussion:** with 50-100 simulations per molecule the tree covers only the first 2-3 plies (4^3 = 64 leaves); the other 30+ moves are decided by the rollout policy. The search then adds little over sampling many rollouts from the learned policy and updating it (policy-gradient style). **The pilot must therefore include that baseline at equal oracle calls; if PUCT does not beat it, the tree is dead weight.**
- **Pilot:** about 32 trees, 1 GPU-hour (about 2 400 evaluations), top-10 oracle score vs number of oracle calls, scaffold diversity, against (a) NMCS level 1 with the oracle, (b) random playouts, (c) the policy-learning baseline above.
- **Cheap prior test (minutes, no GPU):** use a frozen surrogate (or the cheap SA x Lipinski product) as a stand-in oracle to choose the number of simulations and compare PUCT with the policy baseline. A smooth stand-in is only good for comparing algorithms, not for chemistry claims.
- **Not measured:** Uni-Dock cost per ligand against batch size (8, 16, 32, 64) for large ligands, with the crash handled; whether the `fast` search mode is acceptable. This number decides 3.5 h or 10 h.

## 3. PUCT with a learned leaf value network  - discussed 2026-12-10, deferred

- Needs a value of PARTIAL molecules (the surrogate only scores finished ones); the target is the outcome of future random choices, so it is almost unpredictable for early moves. With about 7 000 labels it is a moving target that shapes the visit counts the policy is trained on, so its errors would leak into the policy. Saves search compute, which is not what limits progress today (generation is about half of a round, but the oracle score does not improve, see lead 6).
- Reconsider only at larger scale (many GPUs, about 10^5 labels) or if surrogate-guided NMCS improves and then plateaus for lack of search budget. A hybrid (the oracle for the values the tree uses, the network only to order unvisited children) is the safer form.

## 4. Spend the labels differently

- Docking is about 23 % of a round (round 2: 345 s of about 1 490 s): `label_per_round` could be raised (250 -> 500-1 000) at the price of longer rounds, or labelling could overlap with generation.
- The top slice is flat across rounds 1-3 (40.9, 40.4, 40.2) while its predicted reward is high: more labels for the `uncertain` slice, a diversity term in the acquisition.

## 5. Uni-Dock robustness  - open

- Large ligands (35+ heavy atoms) are docked 3 per call (crash workaround), which makes labelling 3-5 times slower per molecule than the best case; the cause of the crash is unknown (`oracles/CLAUDE.md`). A fix or a different build (UniDock-Pro was checked on paper only) would speed labelling and make big oracle batches possible.

## 6. Does the campaign improve the molecules?  - in progress

- Per-round check (random slice = unbiased sample of the candidates, top slice, best 10, heavy atoms, SA): rounds 1-3 show no trend (random slice GenScore 37.7, 35.8, 39.9; top 40.9, 40.4, 40.2; molecules of about 35 heavy atoms, GenScore rises with size). Round 4 is the first with `width: 0`, timeout 200 s.

## 7. Smaller items

- GNINA accuracy through the Vina box (not re-benchmarked; earlier numbers used an autobox), `gnina*` oracles and ChemBERTa never exercised in a real campaign, Boltz-2 audit tier (Phase 5 of the campaign plan), prospective check of the surrogate against Boltz-2 on about 30 molecules.
- Calibration of the `worst` / `best` bounds of the surrogate factor in the product reward (15 / 50 for `genscore_mean`).
- The surrogate-guided searches drifted to large, floppy molecules before `lipinski^0.5` was added to the reward; a check that the reward still pays for size alone (GenScore rises with heavy atoms).
