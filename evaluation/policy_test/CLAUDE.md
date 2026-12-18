# evaluation/policy_test/ (2026-12-11 .. 12-15)

One-off experiments on the persistent search policy (scratch scripts kept as a record; some have hard-coded scratchpad paths). The production fit is `learning/policy_fit.py` (tables) and `learning/policy_net.py` (network); these scripts replay SMILES with `reach_graph.build`, the campaign replays recorded move sequences.

- **Does a policy fitted from labels move the oracle score beyond size?** `replay.py` -> `fit.py` -> `sample.py` -> `label.py` -> `analyse.py` (advantage-weighted log-likelihood of the three GNRPA tables, scaled to a KL budget, 400 molecules per arm labelled with Uni-Dock + GenScore). Yes, with a dose-response in the KL budget: GenScore at equal size +0.2 / +0.9 / +1.7 / +2.1 at on-policy KL 0.02 / 0.05 / 0.11 / 0.23; a raw (not size-adjusted) advantage mostly learns size.
- **Uniform start instead of the drug prior** (`uni_*.py`): worse; the prior is worth more than it costs at this label budget (uniform + policy stays 1.3-1.7 GenScore points below prior + policy).
- **Fourth "shape" table** (`shape_*.py`): raises held-out likelihood (24.5 -> 39.7-45) but gives no better sampled molecules (over two seeds never above three tables), so it is off by default. `shape_dock_batch.py`: Uni-Dock cost vs batch size (about 5 s fixed per call, 0.5 s per molecule beyond, best 0.53 s per molecule at batch 32).
- **Selection-bias diagnostic of the production fit** (`selection_bias.py`, `EXPERIMENTS.md` 3.8): inconclusive, no sign of bias, low power.
