# Open leads

Ideas that are not done, with the evidence that exists today. One entry per lead: why, what is known, the cheapest test. Add the date when an entry changes. (`ROADMAP.md` is the owner's list of finished work; the change log in `CLAUDE.md` records code changes.)

**Status 2026-12-16:** leads 1-3 are implemented (persistent GNRPA policy with tables or network, PUCT, AlphaZero modes; results in `EXPERIMENTS.md` 3.3-3.6): they work mechanically and gain +0.05..+0.13 on the oracle label, but nothing shows better binders. Lead 6 is the live one: the oracle-validity question (`docs/HANDOVER.md` section 4, `EXPERIMENTS.md` 3.22). Leads 4, 5, 7, 8 are open.

## 1. Learned move policy for the playouts (NMCS)  - proposed 2026-12-10, owner likes it

- **Why:** the only learned guidance of the searches is a value of finished molecules (the surrogate). The move prior of the playouts is still the n-gram table from a drug library (`heuristic_weight`), and `pruning_move_tr` 0.001 removes moves by the same table.
- **Idea:** train a policy on the move sequences of the best labelled molecules (the campaign buffer already has thousands of oracle labels), and use it instead of, or as a correction on top of, the n-gram prior in the playouts. NRPA (`search/nrpa.py`) already adapts a 16-weight policy online and is the closest existing code.
- **Cheapest test:** same NMCS and surrogate, n-gram prior vs learned prior, equal playouts; compare the oracle score of the random slice per round (see lead 6).
- **Open:** policy form (logit correction on top of the n-gram prior is the smallest model), training target (top-k molecules vs reward-weighted), diversity (a policy fitted to the best molecules is mode-seeking).

## 2. PUCT with the oracle as the leaf evaluation  - discussed 2026-12-10; implemented 2026-12-14 (see lead 3 and the root change log: `algorithm: puct`, leaf evaluator = the surrogate product, not the oracle; not yet run for real)

- **Idea:** replace NMCS by PUCT; every simulation ends in a real Uni-Dock + GenScore evaluation of a rollout-completed molecule; the policy is learned from visit counts. No value network, so no second learned approximator in the loop (see lead 3).
- **Numbers (measured / derived):** NMCS level 2 at `width: 0` needs about 17 000 playouts per molecule (width 8: 55 000, measured on one search); a node has 4.1 legal moves on average (median 4, p10-p90 1-8). The oracle costs 1.2-1.7 s per molecule in the campaign (1.1-1.6 s of it Uni-Dock; large ligands are docked 3 per call because of the crash workaround, `oracles/CLAUDE.md`), about 0.26-0.54 s per ligand in large batches of smaller molecules. So 250 molecules x 100 simulations = 25 000 oracle calls = about 3.5-10 h (0.5-1.5 s per call); x 50 simulations = 12 500 calls = about 2-5 h; the campaign makes 250 labelled molecules per round in 25-33 min.
- **Batching:** one leaf per tree per round across 32-64 independent trees (virtual loss only as a small within-tree batch of 2-4): with about 4 children per node and a few hundred simulations in total, a large virtual-loss batch leaves the tree with a handful of feedback steps.
- **Backups:** single-player optimisation, so max or top-k backups, Q normalised before it is mixed with the prior term.
- **Caveat found in the discussion:** with 50-100 simulations per molecule the tree covers only the first 2-3 plies (4^3 = 64 leaves); the other 30+ moves are decided by the rollout policy. The search then adds little over sampling many rollouts from the learned policy and updating it (policy-gradient style). **The pilot must therefore include that baseline at equal oracle calls; if PUCT does not beat it, the tree is dead weight.**
- **Pilot:** about 32 trees, 1 GPU-hour (about 2 400 evaluations), top-10 oracle score vs number of oracle calls, scaffold diversity, against (a) NMCS level 1 with the oracle, (b) random playouts, (c) the policy-learning baseline above.
- **Cheap prior test (minutes, no GPU):** use a frozen surrogate (or the cheap SA x Lipinski product) as a stand-in oracle to choose the number of simulations and compare PUCT with the policy baseline. A smooth stand-in is only good for comparing algorithms, not for chemistry claims.
- **Not measured:** Uni-Dock cost per ligand against batch size (8, 16, 32, 64) for large ligands, with the crash handled; whether the `fast` search mode is acceptable. This number decides 3.5 h or 10 h.

## 3. PUCT with a learned leaf value network  - discussed 2026-12-10; implemented 2026-12-14 (`net` section, `configs/campaign_puct.yml`; not yet run for real)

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

## 8. Persistent policy of the sample campaign: a stationary fit target and a steadier fit  - discussed 2026-12-15

Evidence (`campaign_sample_net4`, `net5`; root change log 2026-12-15): the network policy fit stalls in some rounds (net4 rounds 3-6: held-out gain about 0, KL 0.11-0.23 of the 0.6 budget, scale at the 1.5 cap; net5 with a 5-round window: full KL in rounds 1-4, a softer stall in rounds 5-7, held-out gain 0.5-1.3), the warm-start checkpoint often wins (best epoch 0-1), and the gain over the prior's playouts plateaus at about +0.10 from round 15 in net4. Suspected cause (NOT shown): the advantage baseline is the mean reward of the fitted molecules of the same size, so as the data come from better policies the advantages shrink. In order:

- **Anchored baseline (built 2026-12-15, `policy.baseline: reference`, `configs/campaign_sample_net6.yml`; TRIED, did not help: stopped after round 3, gain the same as net5 and the policy fit weaker, scale at the 1.5 cap with KL 0.48-0.49 of 0.6; the scale cap and the all-positive advantages are the open points):** advantage = reward minus what the round-0 playouts reach at that size, a fixed target, whatever the window. Caveats: the advantages are mostly positive (a reward-weighted imitation of the buffer, which can sharpen towards the earlier policies; the KL budget bounds it), the round-0 playouts cover large sizes thinly (the baseline extrapolates by a slope), and the held-out gain is on another scale than before. Test: policy_gain / policy_kl / gain vs prior / entropy over rounds 1-8 against net5. If the stall goes and the gain passes +0.11, drop the hard window for the whole buffer with recency weights and a warm start.
- **Policy ensemble:** the policy network is ONE `PolicyValueNet` (only the surrogate is an ensemble). Members trained on different bags would damp the fit's noise and give an uncertainty: shrink the correction towards the prior where the members disagree, or cap the per-decision KL step. Cost: a fit takes 70-190 s, so about 3x (or the same in parallel), and each lockstep step needs one forward pass per member. Do it if the fit is still jumpy after the anchored baseline.
- **Fit the policy on the surrogate-scored playouts:** each round samples about 20 000 playouts, all scored by the surrogate, and only the 700 labelled molecules reach the policy fit. An on-policy fit on the round's own playouts (a KL step from the previous version, labels only train the surrogate) has plenty of data, no stale samples and no window; it needs the move sequences of all playouts (replay cost) and can exploit the surrogate (uncertainty penalty and the unbiased random slice are the only guards).
- **Trust-region update:** fit the policy as a step away from the previous version on the newest round plus a small replay sample; the soft fit tried the importance-weighted form and failed (24-36 effective molecules), so clip the weights.

## 9. Cyscore as one more non-neural panel member  - 2026-12-17, low priority

- **Why:** a classical four-term empirical function (Cao & Li 2014), no CNN, tiny fitted model. **Known:** on kinase controls the classical functions agree across proteins, but with the non-kinase PARP1 as control Vina and Vinardo fall to chance (`EXPERIMENTS.md` 3.27, correcting 3.26), so a classical function is a plausible protein-aware panel member; Vinardo in the consensus changed nothing (3.27). **Blocker:** the Linux binary is behind a download form that answered 403 from the dev machine; get it by hand from clab.labshare.cn/software/cyscore.html (free for non-commercial use) or ask the authors. **Cheapest test:** `Cyscore protein.pdb ligand.mol2` (all hydrogens) on the first Uni-Dock poses of the 80 benchmark molecules on HER2 / CDK6 / EGFR, as in `evaluation/docking_audit/classical_scores.py`.
