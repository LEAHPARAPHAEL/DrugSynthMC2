# Experiments so far: what was run, what was found, what is open

Written 2026-12-15 from the root `CLAUDE.md` change log (which has the detail, the dates and the revert notes) and `LEADS.md` (ideas). Read this first
when continuing campaign work. Everything is HER2 (3PP0) unless said otherwise. **Every number below is from ONE seed and one oracle pipeline**; round-to-round
noise of the gain over the prior is about +-0.02, so differences smaller than that are not findings.

## 1. How to read the metrics (`rounds.jsonl`, `report.md`)

| Name | Meaning |
|---|---|
| **gain_all / gain_top** | Mean oracle target (`binding_consensus`, 0..1) of the round's labelled molecules (all / the best-by-surrogate "top" slice) minus the mean of the round-0 prior playouts **of the same heavy-atom count** (+-2). The loop's progress measure. Needs 100 round-0 labels. |
| **oracle_top / oracle_random** | Mean oracle target of the top slice / of the `random` slice. In `algorithm: sample` the random slice is the unbiased pool; in `nmcs` / `gnrpa` it is a pick among the searches' best molecules, so it is NOT comparable across algorithm families. |
| **div_scaffolds ("scaffolds per molecule")** | Number of distinct **Murcko scaffolds** divided by the number of molecules, over a random sample of at most 400 of the round's labelled molecules (`learning/diversity.py`). Murcko scaffold = the ring systems plus the linkers between them, side chains removed, atom types kept (benzene and pyridine differ; acyclic molecules share the empty scaffold). 1.0 = no two molecules share a scaffold; 0.45 = on average 2.2 molecules per scaffold. It measures the chemical families in the labelled set, not the sampling. |
| **div_internal / div_novelty** | 1 - mean pairwise ECFP4 Tanimoto of the labelled molecules / 1 - mean similarity to the nearest molecule of earlier rounds. |
| **div_distinct** | **Not the same quantity across algorithms:** for `sample` = distinct molecules per playout of the pool (concentration of the policy); for `nmcs` / `gnrpa` = distinct final results per search (1.00 means every search ended in a different molecule; it says nothing about the harvest). Do not compare across families. |
| **sample_entropy, policy_kl, policy_gain, policy_ess** | Sampling entropy of the policy; KL of the fitted policy from the prior (budget `policy.kl_budget`); held-out gain of the fit over the prior; effective sample size of the soft fit. |
| **holdout_rho / rho_random** | Spearman of the new surrogate on its fixed holdout / of the model that CHOSE the molecules against the oracle on the random slice (prospective). |

## 2. Common setup of the `sample` / `gnrpa` / `nmcs` runs of 2026-12-14/15 (the clean comparison)

Graph generator (`graph.max_mol_weight: 600`), `heuristic_weight 1.0`, seed 1. Reward = product of the surrogate (AttentiveFP x3, `uncertainty_penalty 0.5`,
bounds 0..0.8 on `binding_consensus`) x SA gate (1 up to 3.5, 0 at 6) x QED gate (1 from 0.6, 0 at 0.2), floor 0.05. Oracles `unidock_genscore_cnn` + `sa_score` + `qed`;
label `binding_consensus` = min(GenScore 10..80, GNINA-CNN affinity 5..9) (`oracle.consensus`). Round 0 = 500 prior playouts. Labels per round
top 450 / uncertain 100 / random 150 (700). Surrogate: window 5 rounds, warm start, bagged members (0.7). 8 generation workers; about 100-130 s generation
and 300-340 s labelling per round. `campaign/her2/<name>/rounds.jsonl` has every number.

## 3. The runs, in order

### 3.1 Foundations (2026-12-02 .. 12-10)
Generator fixed (no dead ends), graph generator built (recall 90-97 % of drug-like sets), receptors prepared from PDB (ar 2AM9, her2 3PP0, esr1 2YJA + variants).
Oracles benchmarked on HER2 binders vs decoys: search Vina 0.65 AUROC, Uni-Dock + GenScore about 0.78 (+-0.05 GPU noise), GNINA CNN 0.80-0.86, Boltz-2 0.96 (70-300 s per molecule). Surrogate offline test:
rf / mlp do not beat heavy-atom count on held-out searches, AttentiveFP passes (Spearman 0.72, size-removed 0.58 for `unidock_affinity`); for `genscore_mean` no model beats size. Uni-Dock cannot dock ligands with 48+ torsions (`oracle.unidock.max_torsions 47`) and crashes on batches of large ligands (batch caps).

### 3.2 Search-based campaigns with a surrogate (token and graph generator)
| Run (config) | Key knobs | Result |
|---|---|---|
| `campaign_smoke`, `campaign_rerun` | token game, rf surrogate, NMCS level 2 width 4, 12 searches, 3 rounds | plumbing works, kill -9 resume works; n too small. |
| `campaign_attentivefp` | token game, AttentiveFP, NMCS level 2 (width 8 then 0), 5 rounds | no sustained improvement (random slice 38-40 GenScore, flat). Width 0 gives the same scores as width 8 for a third of the playouts. |
| `campaign_graph` | graph generator, NMCS level 2 width 8 by prior, timeout 1800, 48 searches | one round takes 1.5-2 h (searches 700 s); far too slow. |
| `campaign_noml` | no surrogate, SA level 1 + Lipinski level 2, label everything | baseline: results are small and easy; at equal size beats the graph playouts by +2-3 GenScore. |

### 3.3 Persistent GNRPA policy (labels fitted into tables; searches start from it) (2026-12-11 .. 12-14)
| Run | Key knobs | Result |
|---|---|---|
| `campaign_gnrpa` / `_boltz` | GNRPA level 1, rf surrogate, `policy.use`, `kl_budget 0.15`, audit tier (Boltz-2, 6/round) | oracle score the searches reach rises (gain +3.6 .. +9 GenScore) but Boltz-2 does not follow (exploitation). **Decision: no Boltz-2 audit in routine rounds** (one GPU; 86-90 % of a round). |
| `night`, `night2` | rf / AttentiveFP surrogate (night2 with `surrogate.baseline: size`), reward surrogate x SA | plateau at top-slice GenScore about 45 after round 10; molecules grow to 37-45 heavy atoms (aryl esters), QED 0.1-0.25. The size baseline did NOT stop the growth. Boltz-2 on the top 10: probability 0.27 (benchmark binders 0.54, decoys 0.10), AiZynthFinder solves 1 of 20. |
| `night3` | + QED in the reward, `policy.target: product`, `kl_budget 0.6`, raw GenScore | polynitrile aromatics; late decline (round 41 gain +4 vs +10); Boltz-2 0.14. |
| `consensus` | oracle `unidock_genscore_cnn`, label = min(GenScore, CNN), SA/QED as GATES | best chemistry of the four (anilino-/aryl-triazines, pyridines, no nitriles/esters), Boltz-2 0.28, AiZynthFinder strict-solved 5/10; gain about +0.14 on the consensus scale at round 6, plateau from round 10. **Defines today's reward.** |

### 3.4 PUCT / AlphaZero-style (2026-12-14)
`campaign_puct`, `campaign_alphazero` (6 rounds: gain +0.06 at rounds 5-6, below GNRPA's +0.14), `campaign_alphazero_single(_1000)` (one network for unfinished and finished molecules, oracle outcomes, no surrogate: no gain in 9 rounds, policy cross-entropy learns, value heads barely beat the mean; 1000-episode run's Boltz-2 top-10 0.21). Not pursued further. Pool workers need ONE math thread each (else 3x slower).

### 3.5 `algorithm: sample` (no search; N playouts from a persistent policy, label the shortlist) (2026-12-14/15)
| Run | Knobs that differ | Gain over prior (all), rounds 1..N |
|---|---|---|
| `sample` | tables, `fit: soft`, `tau 1`, `kl_budget 0.6` | +.037 +.024 +.045 -.006 +.045: **the soft fit does not work** (effective sample size 24-36). |
| `sample_adv` | tables, `fit: advantage`, whole buffer, 600 labels, cold surrogate | +.017 +.090 +.107 +.119 (4 rounds): works. |
| `sample_net` | network policy, 8 decisions per molecule, 12 epochs | +.014 +.064 +.061 +.053 |
| `sample_net2` | network, every decision (`policy.nodes: 0`), 30 epochs (early stop at 4-12) | +.046 +.075 +.078 +.094 |
| `sample_net4` (40 rounds) | + policy `window_rounds 3`, warm start, surrogate window 5 / warm start / bagged 0.7, 700 labels | rounds 1-8 +.026 +.026 +.033 +.048 +.069 +.073 +.081 +.083; **plateau +0.10-0.11 from round 15** (+0.107 at 40). Policy fit stalls in rounds 3-6 (held-out gain about 0, KL 0.11-0.23 of 0.6, scale at the 1.5 cap). Label failures in rounds 16-17 (12, 8; cause not looked at). |
| `sample_net5` (stopped at 12) | net4 with policy `window_rounds 5` | no early stall but a softer one at rounds 5-7; gain +.098 at round 12; not better than net4 within noise. |
| `sample_net6` (stopped at 3) | net5 + `policy.baseline: reference` (advantage against the round-0 playouts) | same gain as net5, **fit weaker** (scale at the cap, KL 0.48-0.49). Did not help; kept as an opt-in key. |
| `sample_tables5` (8 rounds) | net5 with `policy.model: tables` | +.015 +.087 +.095 +.128 +.118 +.122 +.052 +.084: **fastest (+0.12 by round 4), then breaks down at round 7** (random-slice oracle 0.23 -> 0.04, rho 0.88 -> 0.32, distinct molecules per playout 0.51 -> 0.22, entropy 0.52 -> 0.37). Over-concentration where the surrogate is wrong. |

### 3.6 Stateless search algorithms on the same pipeline (2026-12-15)
| Run | Knobs | Gain (all), rounds 1..N | Mean over 1-8 | Cost / round |
|---|---|---|---|---|
| `sample_gnrpa` (20 rounds) | `algorithm: gnrpa`, level 2, `gnrpa.iterations 10` (100 playouts), `batch 5`, `harvest 10`, 160 searches, NO persistent policy | +.040 +.026 +.056 +.059 +.056 +.065 +.061 +.065 ... rounds 15-20 mean +0.069 | +0.054 | 16 000 playouts, 115 s |
| `sample_nmcs` (8 rounds) | `algorithm: nmcs`, level 2, `width 2`, `width_sampling prior`, `harvest 250`, 8 searches (one per worker) | +.036 +.084 +.080 +.069 +.055 +.054 +.073 +.080 | +0.067 | about 12 000 playouts, 84 s |
Both are **stable and flat**: nothing is carried between rounds except the surrogate (holdout rho falls to 0.35-0.5 because the candidates are narrow). NMCS has the best top slice per playout (mean oracle_top 0.335) but only 0.45 scaffolds per molecule (8 trajectories per round, harvests are relatives of one trajectory); GNRPA is the most diverse (0.98) and cheapest to run steadily.

### 3.7 Side experiments on the policy (2026-12-11)
Advantage-weighted fit at equal size: GenScore +0.2 .. +2.1 as the on-policy KL goes 0.02 -> 0.23 (best measured); raw reward (no size baseline) mostly learns size; the fourth "shape" table (whole-molecule features) raised the held-out likelihood but not the oracle score (**off by default**, `gnrpa.rates.shape 0`); a uniform start (no drug prior, `heuristic_weight 0`) with 4-5x the KL budget did not catch up with the prior + policy (**the prior is worth keeping**).

### 3.8 Offline selection-bias diagnostic of the policy fit (2026-12-15, `evaluation/policy_test/selection_bias.py`, tables5 buffer)
For rounds k = 2..7 the policy was refitted from the data up to round k in five ways (same Newton fit, window 5, KL budget 0.6) and judged on the RANDOM slice of round k+1 (unbiased draws from the policy that sampled them; importance weights from the stored `logp`). Pipeline checks: the prior reproduces the stored `logp0` to 2e-6, and the `current` refit reproduces the policy that really sampled round k+1 (mean log ratio 0, ESS 150). Mean over the 5-6 rounds:

| variant (fit data / advantage) | Spearman(log ratio, oracle advantage) | SNIS gain, label | ESS of 150 |
|---|---|---|---|
| `current` (all labelled molecules) | = the actual policy (reference, gain 0) | 0 | 150 |
| `random` slices only | +0.13 | -0.026 | 17 |
| `random_all` (random + round 0, no window) | +0.10 | +0.002 | 5 |
| `top` slices only (the biased control) | +0.08 | +0.034 | 12 |
| `resid` (oracle minus the surrogate's PREDICTED reward) | -0.05 | -0.040 | 7 |

**Reading: inconclusive, and not in favour of the selection-bias hypothesis.** The test has little power (fits at KL 0.6 differ from the sampling policy by 5-9 nats per molecule, so the importance weights rest on 1-47 molecules); no variant beats the current fit, the biased `top` fit is not worse than `random`, and the variant built to remove the surrogate's taste (`resid`) is the worst. A rerun at a small KL (0.05) and with two rounds of random slices would have much higher ESS (not done).
**Side finding (from the stored policy versions, not from this test):** the fit at the end of round 6 of tables5 (v7) had a held-out gain of 5.4 (the other fits 24-57), so `scale_to_budget` amplified a nearly signal-free direction to the 1.5 cap to spend the KL budget of 0.6; round 7 is exactly where the random-slice oracle collapsed (0.23 -> 0.07) and the rho fell. The same pattern (scale at the cap, KL below budget) is in net4's stall rounds. One event, no controlled test. Entropy of the sampling fell monotonically 1.1 -> 0.37 over rounds 1-7, i.e. each fit imitates molecules produced by the previous, already concentrated policy.
Open from this: a budget tied to the held-out signal (cap the scale at 1.0 or spend KL in proportion to the held-out gain), a lower `kl_budget` (0.3), and the small-KL rerun of the diagnostic.

### 3.9 Independent check of the top 10 of the four sample-pipeline runs (2026-12-15, `evaluation/top_check.py` + Boltz-2 in chunks)

Top 10 per run by `binding_consensus` (buffers of tables5, net4, gnrpa, nmcs; 40 molecules), AiZynthFinder standard / strict and Boltz-2 (probability of binding, pIC50). `result/top_check_sample_runs/` (`top_check.csv` AiZynthFinder, `boltz2.csv`). Reference: binders 0.54, decoys 0.10, consensus-run tops 0.28, nights 1-2 0.27, night 3 0.09-0.14.

| run | Boltz-2 prob mean (median, max) | > 0.3 / > 0.5 | pIC50 | AiZynthFinder solved (standard / strict) | oracle consensus of the 10 |
|---|---|---|---|---|---|
| gnrpa (no persistent policy) | 0.25 (0.16, 0.59) | 3 / 2 | 5.63 | 3 / 3 | 0.707 |
| net4 (network policy) | 0.24 (0.22, 0.57) | 3 / 1 | 5.98 | 1 / 4 | 0.721 |
| tables5 (tables policy) | 0.16 (0.12, 0.30) | 1 / 0 | 5.65 | 2 / 4 | 0.710 |
| nmcs (no persistent policy) | 0.15 (0.10, 0.40) | 2 / 0 | 5.70 | 0 / 0 | 0.669 |

Reading: all four are far below the benchmark binders (0.54) and at or a little above the decoys (0.10); the consensus-run tops (0.28) are the same level. The ordering gnrpa ~ net4 > tables5 ~ nmcs is suggestive only (n = 10 per run, per-molecule sd 0.15, so a standard error of about 0.05: only gnrpa / net4 against nmcs / tables5 is borderline). The tables run, which concentrated on the surrogate, has no molecule above 0.3 in 9 of 10; nmcs is the worst for synthesizability (0 solved, SA 2.99). Across the 40 molecules Boltz-2 probability and the oracle consensus label are unrelated (Spearman +0.17, p = 0.30), and AiZynthFinder-strict-solved molecules score 0.25 against 0.18 for the unsolved. One seed per run. Operational note: the first attempt (one call for 40 molecules, `oracle.boltz2.timeout` 7200) failed with no result and lost its work folder; a molecule takes about 4 minutes, so run Boltz-2 in chunks of a few molecules (script in the session scratchpad, not kept) with the per-chunk timeout, `keep_files`.

### 3.10 Molecules ranked by Boltz-2 across all top-10 checks (2026-12-15; `result/boltz_ranked/ranked.csv`, `ranked.md`)

Merge of every top-10 check so far (3.3, 3.4, 3.9: nine runs, 96 distinct molecules, 91 labelled by Boltz-2; each run's top 10 by its own label, night 3 twice). Binder probability 0.54 / decoys 0.10 are the benchmark means. **Seven molecules reach 0.5; six of them are also AiZynthFinder-solved (standard or strict).** Top ten:

| rank | Boltz-2 prob | pIC50 | AiZynthFinder std / strict | run (config `configs/<run>.yml`) | round | heavy atoms | SA | QED | SMILES |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.63 | 6.44 | no / yes | `campaign_gnrpa_consensus` | 15 | 27 | 2.30 | 0.55 | `c1ccc(Nc2nc(CNc3cccnc3)nc(-c3ccncc3)n2)cc1` |
| 2 | 0.59 | 5.75 | yes / yes | `campaign_sample_gnrpa` | 15 | 26 | 2.20 | 0.49 | `c1ccc(-c2cccc(Nc3cc4nncn4c4ccccc34)c2)cc1` |
| 3 | 0.57 | 6.67 | no / no | `campaign_sample_net4` | 10 | 26 | 2.49 | 0.62 | `NC(=O)c1nc(-c2ccc(Oc3ccccc3)c(Cl)c2)c(Cl)c(N)c1N` |
| 4 | 0.56 | 6.30 | no / yes | `campaign_gnrpa_consensus` | 15 | 27 | 2.32 | 0.55 | `c1ccc(Nc2nc(CNc3ccncc3)nc(-c3ccncc3)n2)cc1` |
| 5 | 0.53 | 5.89 | yes / yes | `campaign_sample_gnrpa` | 15 | 30 | 2.26 | 0.48 | `CC(=O)Nc1nc(Nc2ccccc2)cc(-c2cncc(-c3cccc(C)c3)c2)n1` |
| 6 | 0.52 | 5.86 | no / yes | `campaign_alphazero_single_1000` | 6 | 30 | 2.55 | 0.35 | `O=c1ccoc2c(Nc3cc(-c4ccccc4)c(F)cc3F)cc3ccccc3c12` |
| 7 | 0.51 | 7.27 | no / yes | `campaign_gnrpa_night2` | 30 | 43 | 2.54 | 0.18 | `O=C(Oc1ccccc1OC(=O)c1cccc(OC(=O)c2cccnc2)c1OC(=O)c1ccccc1)c1cccc(O)c1` |
| 8 | 0.47 | 5.09 | no / no | `campaign_gnrpa_night2` | 1 | 44 | 2.65 | 0.14 | `O=C(Oc1ccccc1)c1cccc(Oc2c(C(=O)Oc3ccccc3)cc(C(=O)Oc3ccccc3)c3cncnc23)c1` |
| 9 | 0.46 | 5.94 | no / no | `campaign_sample_net4` | 34 | 27 | 2.73 | 0.60 | `Cc1cccc(-c2cc(F)cc(-c3c(N)ncnc3-c3ccccn3)n2)n1` |
| 10 | 0.40 | 5.83 | no / no | `campaign_sample_nmcs` | 8 | 32 | 2.64 | 0.48 | `COc1cccc(C=Cc2nnc(-c3ccnc(Nc4ccc5c(c4)OCCO5)n3)o2)c1` |

Config = the YAML file named after the run (knobs as in section 3.3-3.6; `width`, `rounds` and other effort keys were sometimes changed between rounds, see the change log). Selection: top 10 per run by `binding_consensus` (genscore_mean for nights 1-2, night 3 also by the product reward).

Comparison:
- **Winners come from different algorithms**: the consensus GNRPA run (2), pure GNRPA of the sample pipeline (2), the network policy net4 (1, plus 0.46 at rank 9), PUCT one-network (1), night 2 (1). No algorithm owns the top; the tables run and NMCS have none above 0.5.
- **Ranks 1 and 4 are one series** (anilino-triazine with a pyridyl and a pyridylmethylamine, Tanimoto 0.83); every other pair is unrelated (0.10-0.36), so the list is six distinct chemotypes. The series from the consensus run has the best probability and both members are strict-solved.
- **Chemistry**: ranks 1 and 4 are anilino-triazines with pyridines, ranks 5, 9, 10 anilino- / aminopyrimidines with biaryl or pyridine substituents: the hinge-binder-like pattern of kinase inhibitors; rank 2 is a triazoloquinoline aniline, rank 6 a chromone fused to naphthalene, rank 3 a polysubstituted aminopyridine carboxamide with a diaryl ether (the only >0.5 molecule AiZynthFinder fails on, QED 0.62). **Rank 7 (night 2) is a tetra-aryl ester, QED 0.18, the old size/ester exploit that Boltz-2 still rates 0.51; ranks 7-8 are the oldest runs and have the lowest QED.** Not checked: whether the kinase-like motif is real binding or the pose-based oracles' and Boltz-2's shared taste for polyaromatic N-heterocycles.
- **Synthesizability and binding are not in tension here**: 6 of 7 are solved, by a margin of AiZynthFinder strict (200 iterations, 120 s); only 2 of the 7 pass the standard setting (ranks 2 and 5).
- Caveats: Boltz-2 noise per molecule not measured (one run each), n small, the molecules were chosen by each run's own label and are 10 per run, so "the best of a run" rather than the run's quality; Boltz-2 may share training data with HER2 ligands.

### 3.11 What predicts Boltz-2 among the checked top molecules (2026-12-15; CPU only, the 91 molecules of 3.10 joined to their buffer columns)

Spearman with the Boltz-2 binder probability (n = 91, or the 59 molecules of the consensus-era runs that have the CNN columns): `binding_consensus` 0.00 (n = 59), `genscore_mean` +0.19 (all) / 0.00 (consensus era), CNN affinity -0.12 (the sign is wrong: it should be positive), **Uni-Dock Vina-type affinity -0.45** (right sign: lower energy, higher probability; -0.47 with heavy atoms removed), **CNN pose probability +0.38**, **SA score -0.57** (-0.57 with size removed; mean Boltz-2 probability 0.40 for SA < 2.4, 0.26 for 2.4-2.7, 0.14 above 2.7), QED -0.21 (the sign flips in the consensus era, +0.18), heavy atoms -0.08 (-0.36 in the consensus era). Reading: the label the loops optimise (GenScore / CNN affinity, alone or as the consensus) does not track Boltz-2 inside the top slices; the synthesizability score and the Vina-type energy, which the consensus does not use, do. Caveats: post-hoc, n = 91, range-restricted (each run's own top 10), runs of different eras and objectives mixed, not within-run, correlation only. Not a validated reward; it says where to look and what a larger unselected Boltz-2 sample must test.

Addendum (same day, with bootstrap intervals and partial correlations). **QED has no reliable relation to Boltz-2:** Spearman -0.21 [-0.39, -0.02] over all 91, -0.04 [-0.26, +0.19] without nights 1-2, +0.18 [-0.07, +0.40] in the consensus era, +0.20 [-0.12, +0.47] in the sample runs; with heavy atoms removed it is negative in every subset (-0.38 / -0.32 / -0.12 / -0.10), i.e. at equal size a higher QED goes with a slightly LOWER probability. QED correlates -0.78 with heavy atoms (and +0.06 with SA), so it mostly measures size; where Boltz-2 prefers smaller molecules (consensus era, rho with size -0.36) QED looks positive, which is that confounding. **Corrections to the paragraph above:** the SA and Vina-type / CNN signals overlap. On the 59 molecules with CNN columns: SA -0.53, SA with size removed -0.38; Vina-type energy -0.45 raw (n = 91, [-0.59, -0.27]) and -0.27 with size and SA removed; CNN pose probability +0.38 raw ([+0.12, +0.59], n = 59) and +0.22 with size and SA removed. So SA is the most robust predictor, the energy and the pose probability add a weaker signal beyond it.

### 3.12 Which product formula tracks Boltz-2? (2026-12-15; `evaluation/boltz_formulas/`, `result/boltz_formulas/{molecules,formulas}.csv`)

244 distinct molecules with a Boltz-2 label (91 top-10 picks, 23 audit-run molecules, 50 generated molecules chosen at GenScore extremes + random, 80 benchmark binders / decoys), ALL relabelled in one batch (Uni-Dock + GenScore + GNINA CNN rescoring, SA, QED), 387 product formulas (binding term: GenScore G, CNN affinity C, Vina-type energy V, CNN pose probability P and their min / mean / product; times SA and QED gates with exponents 0.5-2). Bounds and gates in `evaluation/boltz_formulas/CLAUDE.md`. Spearman with the Boltz-2 probability on the 164 generated molecules [95 % bootstrap]; benchmark AUROC = known HER2 binders vs decoys (80, independent of Boltz-2):

| formula | Spearman, generated 164 | all 244 | size removed | mean Boltz-2 of its top 20 | benchmark AUROC |
|---|---|---|---|---|---|
| **current consensus config** min(G,C) x SA(3.5-6) x QED | +0.12 [-0.03, +0.27] | +0.04 | +0.13 | 0.18 | 0.67 |
| **current night-3 style** G x SA(3.5-6) x QED | +0.09 [-0.07, +0.24] | +0.01 | +0.12 | 0.18 | 0.66 |
| G alone / min(G,C) alone | +0.35 / +0.33 | +0.34 | +0.38 | 0.23 | 0.80 / 0.79 |
| V alone (Vina-type energy) | +0.50 [+0.37, +0.61] | +0.39 | +0.54 | 0.27 | 0.65 |
| SA strict alone (1 at SA <= 2, 0 at 4.5) | +0.44 | +0.31 | | | 0.56 |
| V x SA strict | +0.56 | +0.42 | +0.58 | 0.26 | 0.64 |
| mean(V,C) x SA strict | +0.55 [+0.42, +0.65] | +0.43 | +0.59 | 0.29 | 0.68 |
| mean(V,P) x SA strict | +0.58 [+0.46, +0.68] | +0.38 | +0.58 | 0.30 | 0.67 |
| G x V x SA strict | +0.55 [+0.42, +0.66] | +0.45 | +0.58 | 0.28 | 0.77 |
| min(G,V) x SA strict | +0.56 | +0.42 | +0.58 | 0.35 | 0.72 |
| min(G,C,V) x SA strict | +0.55 | +0.43 | +0.58 | 0.35 | 0.73 |
| G x SA strict | +0.51 | | +0.53 | 0.34 | |
| (random 20 of the generated 164; best possible top 20) | | | | 0.17; 0.44 | |

Findings: (1) **The formulas in the configs (G or the consensus label times the configured SA gate and QED) do not track Boltz-2 on generated molecules (Spearman 0.09-0.12, top 20 as good as random); every other formula in the table beats it by +0.23 to +0.46 (paired bootstrap, intervals exclude 0).** (2) **QED lowers the correlation in every row** (G 0.35 -> 0.07, V 0.50 -> 0.23; a half exponent halves the damage); it measures size (-0.78 with heavy atoms), and Boltz-2 does not reward it. (3) **The configured SA gate (full credit up to 3.5) is flat for these molecules (almost all have SA < 3.5), so it does nothing; a gate starting at 2.0 (to 4.5) lifts every binding term from 0.3-0.5 to 0.5-0.58.** SA has a stronger exponent plateau (SA^1 vs SA^2 equal). (4) **Among binding terms the Vina-type energy tracks Boltz-2 best (0.50 alone) and CNN pose probability next (0.40); GenScore (0.35) and CNN affinity (0.21) least**, but GenScore is by far the best at separating KNOWN binders from decoys (benchmark AUROC 0.80 against 0.65 for V), so a formula using only V x SA matches Boltz-2 on generated molecules best and separates real binders worst. The compromise formulas that keep G, V and a strict SA (G x V x SA strict, min(G,V) x SA strict, min(G,C,V) x SA strict) reach 0.55-0.56 on generated molecules and 0.72-0.77 on the benchmark. (5) The top 15 formulas lie within 0.03 of each other (0.55-0.58) with intervals of +-0.10: they cannot be ranked. (6) Selection-bias check: best of 380 formulas on one random half of the 164 gives +0.59 there and +0.54 on the other half (shrinkage 0.05, and the winners all belong to the one family V / P x strict SA), so the family is real, the single winner is not.

Caveats: (a) Boltz-2 is a proxy, not a measurement; where its taste differs from the oracles' (it prefers small, easy-to-make molecules), agreeing with it also means copying its bias, and the benchmark AUROC is the only independent check here (HER2 binders / decoys, where GenScore beats V). (b) The top-10 populations were SELECTED by GenScore / the consensus label and are range-restricted in every variable (GenScore sd 7.5 against 10-16 elsewhere, SA 0.38 against 0.5-0.9), which attenuates all correlations and probably the label-based ones most; inside the wide-range audit run (n = 23) the current formula correlates +0.66 and V +0.23, inside the 50 GenScore-extreme generated molecules +0.01 and +0.31, so the evidence about the label is mixed at the small n. (c) The 244 molecules come from 9 runs and one benchmark, not from one unselected sample; the stratified Boltz-2 sample proposed in 3.11 is still the clean test. (d) Oracle noise: labels recomputed in one batch (conformers / GPU noise about +-0.05 in the rank correlation of the oracle itself). (e) 387 formulas were looked at; the numbers in the table are from the formulas named in advance by the owner plus the best of the grid, intervals are per formula, not corrected for the search.

### 3.13 Run A (no QED) round 1, and Lipinski instead of QED (2026-12-16; `evaluation/boltz_formulas/{lipcheck,sizenorm}.py`)

**`campaign_sample_gnrpa_v` round 1 (surrogate trained on the 452 labelled reference playouts only, min(G,C,V) x strict SA):** the 700 selected molecules average 38.4 heavy atoms (p90 44, max 47; old run 27.1 / 31 / 40), 5.8 rings; top slice 41.7 atoms, QED 0.19, **oracle consensus 0.094 against 0.239 for the random slice** (Vina-type -6.0 vs -9.4 kcal/mol; GenScore 26.7 / 30.4), gain over the reference -0.03 / -0.09 (top), rho on the random slice -0.17, 46 label failures, labelling 1345 s (three to four times slower: big molecules prepare and dock slowly). **The formula with TRUE labels does not reward these molecules** (its mean value over the 654 labelled falls from 0.21 at 22-30 atoms to 0.09 above 42, rho with size -0.38); the surrogate, trained on 21-atom playouts in which every label component grows with size, extrapolated upward (round 1 is the surrogate's worst case). So the failure is the surrogate's extrapolation, not the formula; **whether the loop recovers in round 2 (the 654 big, mostly poor labels now enter the training window) was NOT observed: A was stopped after round 1** (resumable).

**Lipinskiness in place of QED (offline, 244 Boltz-2 molecules, formula min(G,C,V) x SA strict x factor; Lipinskiness computed from the SMILES with the scorer's own sub-scores, hydrogens included, factor = value / 2):**

| factor | Boltz-2 Spearman, generated 164 | all 244 | rho with heavy atoms (244) | benchmark AUROC | mean value at 36-42 / 42+ atoms (48k buffer) | at 42+ atoms (the 654 oversized) |
|---|---|---|---|---|---|---|
| none (A) | +0.55 | +0.43 | +0.11 | 0.73 | 0.11 / 0.11 | 0.09 |
| QED^0.5, full credit from 0.4 (B) | +0.43 | +0.31 | -0.27 | 0.69 | 0.06 / 0.05 | 0.02 |
| QED^1, 0.2-0.6 (old gate) | +0.30 | +0.18 | -0.53 | 0.68 | 0.02 / 0.01 | 0.00 |
| Lipinski^0.5 / ^1 / ^2 | +0.56 / +0.56 / +0.56 | +0.43 | +0.09 / +0.08 / +0.05 | 0.72 / 0.72 / 0.71 | 0.10 / 0.08 (^1), 0.09 / 0.06 (^2) | 0.06 (^1), 0.05 (^2) |
| Lipinski^4 | +0.54 | +0.41 | 0.00 | 0.69 | 0.08 / 0.04 | 0.03 |

Reading: **Lipinskiness costs nothing in Boltz-2 correlation (QED costs 0.12 at its mildest setting) but is a weak size brake**: it equals 1.0 up to about 36 heavy atoms (hydrogens count: the atom term only bites above 70 atoms; it also penalises more than 5 rings and more than 5 donors / 10 acceptors) and 0.72 above 42, so it only acts on molecules that are already oversized; an exponent of 4 gives about the strength of QED^0.5 at 42+ atoms. QED works as a brake at every size because it measures size (-0.78), which is also why it removes the correlation with Boltz-2. Not done: dividing by (heavy atoms / 25)^k (`sizenorm.py`: Boltz-2 +0.55 at k = 0..1, rho with size +0.11 -> -0.10 at k = 1) and a larger `uncertainty_penalty` of the surrogate, both would act on the cause or the size without a rule. No run with these.

### 3.14 Run B, `campaign_sample_gnrpa_vq` (2026-12-16; 15 rounds, pure GNRPA, label min(G,C,V), strict SA gate, QED^0.5 full credit from 0.4)

Finished without alert (0 failed searches; 0-2 label failures in rounds 1-2, none after; about 8 min per round). Gain over the round-0 playouts at equal size (all / top; NOTE the label changed, so NOT comparable with the earlier runs): r1 +0.068 / +0.087, r2 +0.111 / +0.137, r3 +0.128 / +0.150, r5 +0.125 / +0.155, r8 +0.142 / +0.181, r9 +0.145 / +0.180, r12 +0.128 / +0.165, r15 +0.150 / +0.185: a rise to round 8-9, then flat at +0.13-0.15 (top +0.16-0.18). Top-slice oracle consensus 0.27 -> 0.35-0.37 (random slice 0.23-0.27). Diversity stable: scaffolds per molecule 0.95-1.00, novelty 0.70 (r1) -> 0.57-0.58 from round 4 on and flat (not falling). Surrogate holdout rho 0.77 -> 0.50-0.55 from round 6; prospective rho on the random slice 0.2-0.6 (noisy, no trend). Size stayed controlled (round 1: 28.1 heavy atoms, top slice 29-29.5, QED about 0.42, SA about 2.4), unlike run A without QED (38.4 atoms in round 1, stopped). No hard rule against long molecules was needed. Not shown: that the oracle label tracks binding (see 3.11-3.12); the Boltz-2 batch on B's molecules follows in 3.15.

### 3.15 Boltz-2 and AiZynthFinder on 110 molecules of run B (2026-12-16; `result/boltz_run_B/{selected,boltz2,az}.csv`)

110 molecules of B's buffer without a Boltz-2 label: 70 `best` (highest reward on the true labels, pairwise ECFP4 Tanimoto <= 0.7) and 40 `strat` (5 random from each of 8 reward-quantile bins of the rest). WSL crashed after 80 (resumed from the CSV); 109 labelled, 1 Boltz-2 failure. **Boltz-2 probability:** best (69) mean 0.300 / median 0.275 / max 0.79, 29 above 0.3, 8 above 0.5; strat (40) mean 0.201, 8 above 0.3, none above 0.5 (binders 0.54, decoys 0.10, earlier top-10 checks 0.15-0.28). The best group beats the stratified one by about 0.10, which is the evidence that the reward carries signal; the stratified group is still above decoys. Spearman of the columns with the probability (all 80 labelled at first look): reward +0.34, consensus +0.27, GenScore +0.29, CNN +0.22, Uni-Dock energy -0.19, SA -0.23, QED -0.01, heavy atoms +0.01; inside the groups the trends are weak (strat reward -0.14, best +0.18), n = 26-54. **AiZynthFinder** on the 37 molecules with probability >= 0.3: standard 20 solved, strict 28; of the 8 above 0.5, 6 standard / 7 strict (routes of 1-3 steps: Ullmann / Buchwald / SNAr-type couplings). Not solved: the aminopyrazine carboxamide (0.49), the phthalimide (0.52) and the triazine sulfonamide (0.49). Chemistry of the molecules above 0.5 (judged from structure only, no pose analysis): hinge-binder motifs (anilino-pyrimidine / quinazoline, 4-aminopyridine, 4-pyridyl, aminopyrazine carboxamide) with hydrophobic aryl-ether tails; no 4-anilinoquinazoline / pyrrolotriazine core, no Cys805 acrylamide; nearest known HER2 ligand Tanimoto 0.18-0.33; the top score (0.79) is a catechol (PAINS). The comparison with the earlier runs is NOT like for like (selection rule and Boltz batches differ): B's top 10 by consensus label alone (the earlier rule), 4 of 10 newly labelled: **Boltz-2 probability mean 0.237** (0.08-0.39; 2 above 0.3, none above 0.5), i.e. NOT better than the earlier runs' top 10 (gnrpa 0.25, net4 0.24, nmcs 0.15, tables5 0.16, consensus run 0.28, nights 1-2 0.27). So the better molecules of the 110-molecule batch come from the SELECTION (reward on the true labels = consensus x strict SA gate x QED^0.5, mutually dissimilar), not from B's search finding a better consensus label: the formula the molecules are ranked by matters, in line with the formula study (3.12). To test the claim fairly the earlier runs' molecules would have to be ranked by the same rule and labelled (not done). The 4 newly labelled molecules of the top 10 are not solved by AiZynthFinder (standard and strict). Next: hinge-geometry check on the Boltz-2 structures, then formula discovery (restricted forms and monotone model with nested CV, fitness = Boltz correlation on generated molecules + AUROC on the 80 benchmark molecules, SA kept as gate).

### 3.16 Hinge check of the Boltz-2 poses (run B batch, 2026-12-16)

`evaluation/boltz_formulas/hinge_check.py` (output `result/boltz_run_B/hinge.csv`, 114 molecules with a Boltz-2 pose: the 110-molecule batch + the 4 newly labelled top-10 ones). For each pose: the shortest distance between a ligand N or O and the backbone N / O of Gln799, Leu800, Met801 (HER2 hinge; the input sequence is residues 706-993, Met801 = index 96), plus distances to Cys805 SG and Lys753 NZ.

| Boltz-2 probability | n | N/O within 3.5 A of the hinge backbone | median distance |
|---|---|---|---|
| < 0.15 | 27 | 70 % | 2.91 A |
| 0.15-0.3 | 49 | 84 % | 2.89 A |
| 0.3-0.45 | 24 | 92 % | 2.90 A |
| >= 0.45 | 14 | 93 % | 2.88 A |

Spearman(probability, hinge distance) -0.11 (p 0.25). Of the 14 molecules at 0.45 or more, 11 have an aromatic N (two heavy neighbours: pyridine / pyrimidine type) at 2.7-2.9 A from the Met801 backbone N, the classic acceptor hinge contact (the aminopyrazine carboxamide and the phthalimide use an O at 2.8-2.9 A); nobody gets near Cys805 (5-9 A, so no covalent-type pose). Reading: Boltz-2 puts almost every ligand into the ATP site with a hinge contact, including 70 % of the low-probability ones, so the contact does not discriminate and is NOT independent evidence of binding; what it adds is that the high-probability molecules are plausibly posed kinase-hinge binders, not a pocket artefact. A distance of 3.5 A between any N / O and any of three backbone atoms is a loose test (no angle, no donor / acceptor typing). Not done: Uni-Dock / GNINA poses of the same molecules, an interaction fingerprint, the catechol (0.79) is a PAINS artefact regardless of its pose.

### 3.17 Coverage batch for the formula search; where a GNRPA search spends its time (2026-12-16)

**Coverage batch.** `evaluation/boltz_formulas/select_coverage.py` chose 100 molecules (`result/boltz_coverage/selected.csv`) from the buffers of the vq, gnrpa, net4, tables5 and nmcs runs (12-40 heavy atoms, SA <= 6, no Boltz-2 label, pairwise ECFP4 <= 0.7): 40 random round-0 prior playouts (never chosen by a score), 40 with the largest rank gaps (within heavy-atom bins of 4) between two of GenScore / CNN affinity / -Vina-type energy / CNN pose probability (4 pairs, both directions, 5 each), 20 from the lowest quarter of the min-normalised consensus. Boltz-2 labels them in chunks of 4 (`result/boltz_coverage/boltz2.csv`, about 3-4 min per molecule, resumable: `boltz_chunks.py`). Purpose: every Boltz label so far comes from molecules picked by some formula, so the range of the oracle columns is narrow; formula discovery needs a wide one.

**Profile of a GNRPA search** (`python -m evaluation.gnrpa_profile`, the vq config, level 2, 100 playouts, `batch: 5`, one process, CPU with one thread because Boltz-2 holds the GPU; 4 searches after a warm-up, 41 ms per playout): playout (move generation + policy sampling) 64 %, objective 19 % (surrogate 16 %: network collate + forward 15 %, featurisation 1.3 %; QED 2 %; SA 0.8 %), policy adaptation 14 %. The surrogate on CPU costs 8 ms per molecule above a batch of 10 and 21 ms at batch 1 (`predbench`: 12 ms fixed per call), so on CPU batching beyond the existing 5 gains little. The existing `gnrpa.batch: 5` already scores 5 playouts per call (stale policy inside a batch); a policy is a few dictionaries of floats (hundreds of keys per search, about 10 000 over the whole buffer), so memory is not a concern. NOT measured: the objective on the GPU (the campaign's setting) and with 8 workers sharing the GPU; estimate from earlier timings (AttentiveFP + head 2-4 ms per call at 1-8 states) about 8-10 % of a playout. Upper bound of any evaluation speed-up (lockstep across searches, an inference server): 1.1-1.25 x.

**Speed-up of the playout (same day, no behaviour change; see the `CLAUDE.md` change log).** Moves with equal signatures (about half of the 100 legal moves per decision) now share their signature, table keys, prior value and policy shift; seeded playouts, adaptations and three whole GNRPA searches are identical to the old code; playout 18.8 -> 15.7 ms (-17 %) in an A/B of the reference workload. What remains is legal-move generation (about half of a playout) and the adaptation (4.5 ms, Python-bound).

**State cache (same day, `graph.state_cache`, no behaviour change).** In 2 000 playouts of one process 48 % of the states whose moves were computed had been seen before (94 % up to 4 atoms, 41 % at 10-14, 9 % at 15-19), 44 % of the legal-move time; equal states now share their moves, priors and policy codes through an LRU of 1 000 entries (40 MB). Measured gain 1.5 ms per playout (16.7 -> 15.2 ms, -9 %; results identical); about 20 % faster than the morning's code in total. Generation is about a quarter of a round, so a round gets about 4-5 % shorter.

### 3.18 How well does the surrogate of run B learn, and what would the oracle as objective change? (2026-12-16, analysis of the buffer)

The surrogate learns the LABEL (`binding_consensus`), not the product; SA and QED are exact factors. From `rounds.jsonl` and the buffer of `campaign_sample_gnrpa_vq` (prediction stored with every labelled molecule): holdout Spearman 0.73-0.77 in rounds 0-3, 0.50-0.55 from round 6 (the window holds the narrow region the searches visit); prospective Spearman on all labelled molecules 0.46-0.53 from round 4; top-10 overlap 0.3 (chance 0.1). By slice, prediction vs true label: random slice (a random draw of the candidates) 0.20 (rounds 1-3) / 0.50 (4-8) / 0.37 (9-15); uncertain slice 0.21 / 0.24 / 0.44; top slice (the surrogate's best, range-restricted, sd of the true label 0.11) -0.04 / 0.25 / 0.24. Calibration is good: mean prediction minus mean truth within +-0.02 from round 4 in every slice (no winner's-curse bias in the pool). Funnel in true-label reward (consensus x strict SA gate x QED^0.5) against the prior's playouts of round 0 (90th percentile 0.233, 99th 0.354): random slice 66-68 % above the prior's p90 and 25-29 % above its p99 (prior: 10 % and 1 %), top slice 85 % / 50 %, uncertain slice 60 % / 20-30 %. So the searches already generate mostly molecules that pass the oracle filter; the large loss in the funnel is oracle -> Boltz-2 (8 of 109 molecules above 0.5 although all had a high true reward).

Cost: a round is 450 s of which labelling 370 s (700 molecules, 0.53 s each at batch 128; a Uni-Dock call has about 4-5 s of fixed cost, so a batch of 5 would cost 1.3 s per molecule), generation 115 s, training 14 s. The oracle is the bottleneck of the loop either way; the surrogate lets the search look at 16 000 playouts and choose the 700 that are labelled.

### 3.19 Can a small model learn the Boltz-2 probability from a few hundred labels? (2026-12-16, `evaluation/boltz_formulas/learn_boltz.py`)

377 molecules with a Boltz-2 label (297 generated from 15 selection groups, 80 benchmark binders / decoys; the coverage batch contributed its first 20). Features: the oracle columns (GenScore, CNN affinity and pose probability, Vina-type energy, SA, QED, heavy atoms), 15 RDKit descriptors, ECFP4 counts (1024). Models: ridge, random forest, gradient boosting. Cross-validation grouped by scaffold cluster (ECFP4 0.6; 5 folds x 4 repeats) and leave-one-selection-group-out; Spearman with the Boltz-2 probability on the generated molecules only.

- **Single oracle columns and hand formulas** (generated, no training): GenScore +0.24, CNN affinity +0.16, CNN pose probability +0.34, -Vina-type +0.43, -SA +0.42, QED -0.09, heavy atoms -0.06; strict SA gate x Vina-type +0.48 (chosen as the best of 387 formulas on largely these molecules, so optimistic). The formulas of the runs' configs had +0.09 to +0.12 on 164 generated molecules (3.12).
- **Trained models** (random forest): oracle columns only 0.41 (scaffold CV) / 0.33 (held-out group); descriptors only 0.32 / 0.12; ECFP4 only 0.54 / 0.41; oracle + descriptors + ECFP4 **0.59 / 0.50** (size removed 0.60 / 0.51). Ridge and boosting are the same or lower. Standard deviation over the CV repeats 0.01-0.03; the sampling error of one Spearman at n = 297 is about 0.05, so 0.50 against 0.48 (the hand formula) is not a difference.
- **Learning curve** (scaffold CV, n = 60 / 120 / 200 / 300 training molecules): oracle 0.35 / 0.36 / 0.39 / 0.41, ECFP4 0.42 / 0.46 / 0.50 / 0.54, all features 0.45 / 0.51 / 0.55 / 0.58: still rising at 300.
- **Top of the ranking** (top 20 % of the generated by each predictor; all generated: mean 0.208, 10 % above 0.4): hand formula mean 0.286, 22 % above 0.4; GenScore 0.248 / 14 %; all-features forest 0.328 / 34 % (scaffold CV), 0.297 / 28 % (held-out group). About 60 molecules in the top set: the share has an error of about 6 points.
- **Does it learn binding or Boltz-2's habits?** Trained on the generated molecules only and tested on the 80 benchmark molecules: AUROC binders vs decoys 0.77 (ECFP4 forest), 0.72 (all features), 0.68 (oracle columns), against 0.96 for Boltz-2 itself, 0.80 GenScore, 0.65 Vina-type. Some transfer, no better than GenScore; the decoys are ZINC molecules, so "ChEMBL-like" can account for part of it.
- **Reading:** Boltz-2's output on these molecules is partly predictable from simple features (the SA score alone +0.42; fingerprints add the heteroaryl hinge-type motifs seen in 3.16), far better than the objectives the runs used, and about as good as the best hand formula; a learned model has not been shown to beat the formula. What it has not been tested on is the molecules a search would produce when guided by it (the model will be pushed to the corners of its training data): the decisive test is prospective, about 100 Boltz-2 labels of molecules proposed by a search guided by the learned predictor, against run B's equivalents. Labelling cost: 16 molecules per hour, so 1 000 labels are about 60 GPU hours.

**Without any docking column (same day, 381 molecules after 4 more coverage labels).** A feature set a search can compute from the molecule alone (`struct+fp`: 15 descriptors, exact SA and QED, ECFP4 counts) with a random forest: Spearman 0.56 (scaffold CV) / 0.45 (held-out group), against 0.58 / 0.49 with the docking columns added, and 0.54 / 0.41 for fingerprints alone; top 20 %: mean Boltz-2 probability 0.326 / 0.302, 32 % / 28 % above 0.4 (all features: 0.320 / 0.298, 33 % / 28 %; hand formula 0.288, 23 %); descriptors + SA + QED without fingerprints only 0.34 / 0.23. Learning curve of `struct+fp` at 60 / 120 / 200 / 300 molecules: 0.43 / 0.48 / 0.54 / 0.56. So the docking columns add 0.02-0.04, within the noise, and the oracle's contribution is not needed to predict Boltz-2 at this label count; a forest on the molecule alone can be the search objective directly (no distillation into the network surrogate).

### 3.20 GNRPA guided by a forest fitted on the HER2 ligands themselves (2026-12-16, `evaluation/her2_rf.py`, `configs/her2_rf.yml`; CPU, no oracle)

Forest = `surrogate.kind: rf` (ECFP4 counts, 300 trees) on 2 231 ChEMBL HER2 ligands (pChEMBL); reward = forest(mean - 0.25 x tree spread, 4 -> 7 mapped to 0 -> 1) x strict SA gate x QED^0.5, pure GNRPA level 2, no persistent policy, seed 1, serial workers. Honest quality of the forest: CV holding out whole Murcko scaffolds (913): Spearman 0.80 (heavy atoms alone 0.43), AUROC for pChEMBL >= 7 0.89 (series structure of ChEMBL still helps both sides; the trainer's hash holdout gave 0.83). Searches cost 5 s (100 playouts) and 87 s (900 playouts) each; no GPU.

| | prior playouts | GNRPA 100 pl (96 searches, 884 mol.) | GNRPA 900 pl (48 searches, 423 mol.) | known ligands >= 7 | docking run B top 400 |
|---|---|---|---|---|---|
| forest prediction, median / p90 | 5.40 / 5.85 | 5.99 / 6.30 | **6.54 / 6.72** | 7.60 / 8.26 (in-sample) | 5.80 / 6.25 |
| share predicted >= 7 | 0 | 0 | 0.7 % | 90 % | 0 |
| heavy atoms, median | 20 | 20 | 23 | 36 | 31 |
| SA / QED, median | 2.8 / 0.62 | 2.1 / 0.71 | 2.0 / 0.64 | 2.9 / 0.33 | 2.5 / 0.40 |
| internal diversity (1 - ECFP4 Tanimoto) | 0.885 | 0.789 | 0.694 | 0.773 | 0.839 |
| scaffolds per molecule | 0.67 | 0.70 | 0.60 | 0.52 | 1.00 |
| nearest known ligand (>= 7), median Tanimoto | 0.20 | 0.27 | 0.34 | - | 0.24 |
| share with a >= 7 ligand at Tanimoto >= 0.4 / >= 0.6 | 0.4 % / 0 | 1.9 % / 0 | **21.7 % / 0.2 %** | - | 0.5 % / 0 |
| 4-anilinoquinazoline | 0 | 0.7 % | **21 %** | 43 % | 0.8 % |
| aryl-NH-aryl | 6 % | 75 % | 93 % | 77 % | 33 % |
| triazine / aminopyrimidine | 2 % / 3 % | 11 % / 17 % | 15 % / 9 % | 0 / 2 % | 5 % / 9 % |
| halo-aryl, amide | 31 %, 23 % | 24 %, 19 % | 27 %, 27 % | 65 %, 65 % | 35 %, 15 % |
| acrylamide, basic amine, alkyne | 1 %, 22 %, 0.6 % | 0.2 %, 1.5 %, 0 | 0, 1 %, 0 | 36 %, 52 %, 10 % | 0, 2 %, 0.5 % |

- **A first attempt failed for a setup reason:** with the bounds 5.5 -> 8.5 and penalty 0.5 the reward of most molecules sat at the floor (the forest predicts about 5.4 for the generator's molecules, so mean - 0.5 x spread was below 5.5), the searches only minimised size (15 heavy atoms, forest 5.2, below the prior's 5.4). Kept in `result/her2_rf_v1_floored/`. Lesson: calibrate the factor bounds on the prior's own predictions first.
- **What the search finds:** the forest steers GNRPA straight to the HER2 kinase-inhibitor chemotype: 4-anilinoquinazolines and anilino-pyrimidines / -triazines (the lapatinib / neratinib hinge binder) in 21 % of the molecules (prior: none), aryl-NH-aryl in 93 %; every top-20 molecule is a quinazoline or pyrimidine with an aniline. They are small (23 heavy atoms against 36 for the known ligands), SA 2.0, QED 0.64 (known ligands 0.33), 22 % of them within Tanimoto 0.4 of a potent ligand and almost none within 0.6; the forest rates them 6.5-7.1, i.e. never as high as the real ligands (7.6): they are the bare pharmacophore without the solubilising tail / aniline decoration / acrylamide warhead (acrylamide, basic amine, amide, halo-aryl all far below the known ligands).
- **Diversity:** between the prior's 0.885 and the known ligands' 0.773 at 100 playouts (0.79), lower at 900 playouts (0.69; inside one search 0.52; scaffolds per molecule 0.60, 7.5 % of result pairs of different searches above Tanimoto 0.5): the search converges on one family. Run B's docking molecules were more diverse (1.00 scaffolds per molecule) and far from the known ligands (nearest 0.24, forest 5.8, the forest does not like them).
- **Caveats:** nothing here says the molecules bind: the forest (a ligand-based model, in-sample for the known ligands) judges its own optimum, the generator's molecules lie far from the training set (the forest is poorly calibrated there: predicted tree spread 0.98 against 0.41 on known ligands), and the 15 % triazines (absent from the known ligands) look like a corner the forest rewards. No docking, Boltz-2 or AiZynthFinder was run (GPU busy with the coverage batch). One seed, one run per setting. Not tried: a larger `uncertainty_penalty` (to stay near the training data), more rounds with a persistent policy, a fingerprint + descriptor forest, checking the top molecules with Boltz-2 / Uni-Dock (the decisive test).

**Oracle check (same day, `evaluation/her2_rf_label.py`, `configs/her2_rf_label.yml`; Uni-Dock + GenScore + GNINA CNN, the campaign's oracle, GPU freed by stopping the coverage Boltz-2 batch at 52 labels):** 884 + 423 forest-guided molecules, 300 prior playouts, 150 known ligands (>= 7), run B's top 400 by label (same oracle, from its buffer).

| set | n | heavy atoms | GenScore | CNN aff. | Uni-Dock (kcal/mol) | consensus | vs prior at equal size: GenScore / Uni-Dock / consensus |
|---|---|---|---|---|---|---|---|
| prior playouts | 300 | 20.6 | 22.5 | 5.32 | -7.67 | 0.094 | - |
| forest GNRPA, 100 playouts | 884 | 20.7 | 25.0 | 5.80 | -9.24 | 0.168 | +1.6 / -1.2 / +0.057 |
| forest GNRPA, 900 playouts | 423 | 23.5 | 29.5 | 6.30 | -10.22 | 0.249 | +2.8 / -1.8 / +0.091 |
| known ligands >= 7 | 150 | 36.2 | 50.4 | 7.58 | -9.75 | 0.469 | (+19 / -2.5 / +0.31, see caveat) |
| docking run B top 400 | 400 | 30.8 | 49.9 | 7.63 | -11.33 | 0.561 | (+19 / -3.3 / +0.37, see caveat) |

- The forest moves the oracle scores up from the prior at equal size (GenScore +2.8, Uni-Dock -1.8 kcal/mol at 900 playouts, consensus 0.09 -> 0.25) although it never saw an oracle label, so its HER2-ligand knowledge carries over to docking; 2 % of its molecules reach run B's lowest consensus value. It is far below a search that optimises the oracle itself: run B's GenScore is 50 against 29.5, and its Uni-Dock energy -11.3 against -10.2. Interesting: at 23 heavy atoms the forest's molecules dock (Vina-type -10.2) as well as the known ligands do at 36 atoms (-9.75), but the CNN affinity and GenScore, which reward large ligands, put them at 6.3 / 29.5 against 7.6 / 50.
- Caveat of the two bottom rows: the equal-size reference is the prior in bins where it has few molecules (34+ atoms: 27 of 300; the known ligands have 112 of 150 there), so the +19 is noisy; the forest rows sit in the bins 18-29 where the prior has 34-51 molecules.
- Does the forest agree with the oracle inside a set? Spearman(forest prediction, consensus): 0.32 (100 playouts), 0.15 (900 playouts), 0.16 for the known ligands (in-sample), 0.05 for run B's top. Heavy atoms vs GenScore: 0.57-0.77 in the forest sets. So the forest and the docking oracle share a coarse signal (pharmacophore, size) but not a fine ranking, and run B's best molecules (pyridyl-pyrimidines with 31 atoms) are seen by the forest as ordinary (5.8). The best forest molecules by consensus (0.52-0.63) are anilino-pyridines, -quinazolines and -thienopyrimidines at 22-31 heavy atoms, forest 6.3-7.0.
- Boltz-2 on the forest's molecules: not run (the coverage batch was stopped at 52 of 100 labels, 52 saved in `result/boltz_coverage/boltz2.csv`, resumable); that remains the decisive independent check.

### 3.21 Formula discovery against Boltz-2 and the ChEMBL forest as a Boltz predictor (2026-12-16, `evaluation/boltz_formulas/{labels,discover}.py`)

409 Boltz-2-labelled molecules (329 generated from 10 sources, 80 benchmark binders / decoys) with the campaign oracle's columns. `discover.py` searches product formulas (the `product` scorer's form: clipped-linear terms with bounds from the training quantiles, exponent 0.5 / 1 / 2, floor 0.05, at most 4 terms, 0.01 parsimony per term) over the oracle columns, SA, QED, heavy atoms and 14 RDKit descriptors; fitness = 0.7 x Spearman(generated) + 0.3 x (2 AUROC - 1) of the benchmark. Greedy forward selection INSIDE every training fold; scored on held-out molecules only (4 x 5 folds of whole ECFP4 clusters at 0.6, and leave-one-source-out). Spearman with the Boltz-2 probability on held-out generated molecules (mean over folds; sd over folds 0.06-0.10, 0.2-0.3 for leave-one-source-out):

| method | scaffold-cluster folds | leave-one-source-out | top-20 % Boltz-2 (cluster) |
|---|---|---|---|
| **forest on the molecule alone (descriptors + SA + QED + ECFP4)** | **0.579** | **0.419** | 0.319 |
| hand: strict SA gate x Vina-type energy | 0.455 | 0.397 | 0.279 |
| DISCOVERED formula (nested) | 0.419 | 0.297 | 0.305 |
| monotone boosting on the oracle columns | 0.414 | 0.223 | 0.276 |
| config vq formula (min(G,C,V) x strict SA x QED^0.5) | 0.407 | 0.332 | 0.312 |
| -Vina-type alone / -SA alone | 0.405 / 0.397 | 0.279 / 0.395 | 0.263 / 0.260 |
| ridge on oracle + descriptors | 0.368 | 0.110 | 0.284 |
| GenScore alone | 0.221 | -0.078 | 0.248 |

- **A discovered formula does not beat the hand formula** (0.42 against 0.46 nested; on all labels it reaches 0.48 in-sample, which is optimistic): `[Vina-type -8.65 -> -10.4]^0.5 x [GenScore 38 -> 50]^0.5 x [SA 3.0 -> 2.1]^0.5 x [sulfur atoms 3 -> 0]`, benchmark AUROC 0.82. Stable terms over the 20 scaffold-cluster fits: SA 20 / 20, Vina-type 18, GenScore 16, number of sulfur atoms 12 (Boltz-2 probability is lower for sulfur-containing generated molecules; not looked into, possibly a data artefact of two sources), everything else <= 3. The formula family is saturated: about 0.45 is what cheap oracle columns give.
- **The forest on the molecule alone is clearly the best** (0.58 / 0.42), without any docking column; the formula family cannot reach it because it cannot use the structure of the molecule. GenScore alone is useless on held-out sources (-0.08).
- **The ChEMBL-trained HER2 forest (3.20) is a weak Boltz predictor on generated molecules:** Spearman 0.24 over the 329 (0.06-0.24 within the large groups, -0.53 on 16 night-3 molecules), partial 0.14 after SA and Vina-type; SA correlates with Boltz-2 at -0.40 but with the forest at -0.02, QED -0.10 / -0.35. So the two models learn different things from different data: Boltz-2's probability on generated molecules carries a ligand-intrinsic "simple, drug-like" component that the forest of measured pChEMBL does not (and vice versa the forest rates size).
- Not done: the 20 forest molecules' Boltz-2 labels (running), formulas with the forest prediction as a term, symbolic regression beyond greedy forward selection, prospective test of any of these in a search.

### 3.22 Boltz-2 ablations: how much of the probability is the ligand, and which settings are enough (2026-12-16, `evaluation/boltz_formulas/boltz_ablate.py`, `result/boltz_ablate/`)

24 generated molecules (<= 32 heavy atoms, picked to spread over the earlier Boltz-2 probability 0.02-0.79, so rank correlations are inflated by the spread), each predicted again with other settings or another protein (one seed, one diffusion sample; GPU shared with other jobs in part, so seconds are only indicative). Spearman with the reference run:

| condition | vs real HER2 + MSA, same settings | mean prob | ligand iptm | complex pLDDT |
|---|---|---|---|---|
| default settings (earlier labels) | 0.97 for `aff1_rec1_s50` (Pearson 0.99, mean abs diff 0.015) | 0.225 | 0.94 | 0.93 |
| HER2 kinase domain, no MSA | 0.93 | 0.243 | 0.92 | 0.86 |
| CDK6 (unrelated kinase), no MSA | 0.85 | 0.200 | 0.91 | 0.86 |
| ESR1 ligand-binding domain (nuclear receptor), no MSA | 0.71 | 0.256 | 0.86 | 0.91 |
| HER2 with the 24 pocket residues mutated to Ala, no MSA | 0.51 | 0.363 | 0.66 | 0.63 |

- **Reduced settings are enough for ranking:** `aff1_rec1_s50` (one affinity sample, one recycling step, 50 sampling steps) keeps Spearman 0.97 with the default labels; 32-37 s per molecule on a free GPU against 3-5 minutes at default (the 143 s logged for that run was measured with the GPU shared, so the speed-up is probably 5-8x, not the 2x first estimated). `aff1` alone was not needed (threshold 0.85 met), `aff1_rec1` and `aff1_rec1_s20` were dropped.
- **The probability is mostly a property of the ligand:** swapping HER2 for an unrelated kinase keeps 0.85, for a nuclear receptor 0.71, and the mean probability does not fall (0.20-0.26 against 0.225). Removing the alignment changes little (0.93). Only destroying the pocket moves it (0.51), and then the mean RISES (0.36) while the ligand iptm and pLDDT collapse (0.66 / 0.63): the affinity head does not read a bad complex as "no binder". So on generated molecules a large part of the Boltz-2 probability is a ligand prior ("drug-like, aromatic, kinase-like"), consistent with 3.21 (SA, a ligand property, correlates -0.4 with it) and with the weak agreement of the target-specific forest. It still separated known binders from decoys at 0.96 (benchmark entry of 2026-12-09), which is compatible: that test is partly ligand-prior too (ChEMBL-like vs ZINC-like), and it was never run with a swapped protein.
- Caveats: n = 24, one seed, molecules chosen for spread, no repeat of the default run (so the noise ceiling of Spearman between two identical runs is unknown, probably below 1), a weak protein-specific signal could hide in the remaining 0.07-0.15 of unexplained rank. Next steps if wanted: the same swap on the 80-molecule benchmark (known binders vs decoys) to see whether the 0.96 survives an unrelated protein, and the reduced setting as the Boltz-2 audit / labelling default (about 5x cheaper).

## 4. Conclusions

1. **The loop works but is oracle-limited:** every algorithm gains +0.05 .. +0.13 on the consensus label over the prior's playouts at equal size; none was shown to produce better BINDERS (independent Boltz-2 on the top 10: 0.14-0.28 vs binders 0.54 / decoys 0.10; older runs). **The gain measures the oracle pipeline, which the loops exploit.** The Boltz-2 check of the sample / gnrpa / nmcs runs (3.9) gives 0.15-0.25 on their top 10, the same level, unrelated to the oracle label.
2. **Reward design matters more than the algorithm:** surrogate x SA gate x QED gate on the consensus label (min of two oracle scores) gave the best chemistry; raw GenScore rewards big flat esters/nitriles.
3. **A persistent policy is what makes progress cumulative**, and what concentrates: tables +0.12 by round 4 then collapse by round 7; network policy slow and steady (+0.10 by round 15, then plateau, still diverse); stateless GNRPA / NMCS never collapse and never exceed about +0.07-0.08.
4. **The policy fit is the weak point:** the network fit often finds no signal (early stopping, warm-start checkpoint wins, scale at the cap), the soft fit fails, the anchored baseline did not help, windows (3 or 5 rounds) change when the stall happens, not whether.
5. **The advantage fit (size-adjusted, `fit: advantage`) is the only fit that works**; `kl_budget 0.6` is used in full by the tables and is probably what concentrates them (never tested lower for the sample runs).
6. **Cost:** network policy fit 55-235 s per round (grows with the window) vs 20-60 s for tables; Boltz-2 70-300 s per molecule is a batch check, not a loop component.

## 5. Knob map (what moved what)

| Knob | Observed effect |
|---|---|
| `policy.fit: advantage / soft` | advantage works, soft fails (ESS 24-36). |
| `policy.kl_budget` | 0.15 (night) -> 0.6 (since night3); the tables use the full 0.6 and concentrate; 0.23 was the best measured dose-response point. Lower budget for the sample runs: UNTESTED. |
| `policy.model: tables / network`, `policy.nodes` | network with 8 nodes/molecule is clearly worse than every decision (0). |
| `policy.window_rounds`, `surrogate.window_rounds` | 3 -> stall rounds 3-6; 5 -> softer stall; whole buffer costs more. Surrogate window 5 + warm start: fit 10-20 s. |
| `policy.baseline: window / reference` | reference did not help (fit weaker). |
| `sample.epsilon` / `gnrpa.epsilon` | 0.05 prior floor in all runs; a LARGER floor: untested. |
| `sample.shortlist / pool_random`, `label_per_round` | 2000 / 300 and 450 / 100 / 150; label budget and acquisition slices untested beyond that. |
| `gnrpa.iterations`, `gnrpa.batch`, `gnrpa.alpha`, `gnrpa.rates`, `gnrpa.adapt` | only iterations 10 (level 2) and batch 5 used in a campaign; a level-3 / N=6 test in 2026-12-11 on an SA objective gave better molecules at equal playouts than level 2 N=10. |
| `width`, `width_sampling: prior`, `level`, `harvest` (NMCS) | width 2 level 2 = 78 s per search; width 8 level 2 = 700 s; level 1 width 8 = 6.4 s per search. `width 0` equals width 8 for a third of the playouts (token game). |
| `surrogate.baseline: size`, `surrogate.uncertainty_penalty`, `surrogate.member_fraction` | size baseline did not stop size growth; others not ablated. |
| `oracle.consensus`, SA / QED gates | the consensus min + gates is what changed the chemistry. |
| `net.epochs`, `net.warm_start`, `net.patience` | net2: 30 epochs never reached (stops at 4-12); warm start often wins the epoch 0. |

## 6. Not done / open (cross-reference `LEADS.md`, lead 8)

- **Independent validation of the winners** (Boltz-2 on the top 10 of tables5, net4, gnrpa, nmcs: about 2-2.5 GPU hours): is a higher gain a better binder, or a better exploit?
- **Seed repeat** of one cheap run (pure GNRPA 8 rounds, seed 2, about 1 h): the noise floor of every comparison above.
- **Persistent policy that does not collapse**: a lower `kl_budget` (0.2-0.3) or a larger `epsilon` for the tables; an ensemble for the policy network (one network only; the surrogate is the only ensemble); a trust-region fit.
- **Train the policy on the surrogate-scored pool** (about 20 000 playouts per round) instead of the 700 labelled molecules; needs the move sequences of all playouts.
- **GNRPA with carry-over** of the adapted policy between rounds (label-free, from the searches' own adaptation).
- **GNRPA / NMCS knobs** never swept in a campaign (`iterations`, level 3, `alpha`, `rates`, `epsilon`).
- Hybrids never run on this pipeline: persistent policy + GNRPA/NMCS searches (the old `consensus` run was GNRPA level 1 + tables); more NMCS searches of lower level (width 8 level 1 at 6.4 s); NMCS and GNRPA beyond round 8 / 20 for NMCS.
- Unchanged older items: other targets (AR, ESR1), Vina-GPU (needs a native Linux GPU), the 12 / 8 label failures of net4 rounds 16-17, ChemBERTa / `gnina*` oracles never run in a campaign.
