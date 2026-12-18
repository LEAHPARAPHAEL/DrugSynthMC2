# evaluation/policy_test/ (2026-12-11)

One-off experiment (scratch scripts kept as a record, hard-coded scratchpad paths in `D`; run in this order from the repo root with `.venv/bin/python`):
`replay.py` (replay the labelled graph molecules of `campaign_graph` / `campaign_noml` through the generator, keep `(codes, beta, chosen)` per step) -> `fit.py` (advantage-weighted log-likelihood of the three GNRPA tables, diagonal Newton steps, L2 to the prior, 80/20 held-out selection; advantage kinds `adv` = reward minus the mean of molecules within +-2 heavy atoms, `raw` = minus the global mean, `elite` = top 15 % of the size-adjusted residual) -> `sample.py` (scale each fitted policy to a mean KL per step from the prior, sample 400 distinct molecules per arm, no epsilon floor) -> `label.py` (Uni-Dock + GenScore, buffer `data/buffers/her2/policy_test`) -> `analyse.py` / `diversity.py`. Results: `result/policy_test/` (`analysis.txt`, `arms.json`).

(The production version of the fit is `learning/policy_fit.py`, used by the campaign loop; these scripts replay SMILES with `reach_graph.build`, the campaign replays the recorded move sequences.)

Question: does a policy table fitted from labelled molecules shift the oracle score of new molecules beyond what size explains? Answer (single run, HER2 / 3PP0, n = 400 per arm): yes for `adv`, with a dose-response in the KL budget; see the root change log.

Uniform start (2026-12-11): `uni_gen_label.py` (uniform playouts + sequences, labelled) -> `uni_arm.py name cache none 3 KL seed` (fit with `heuristic_weight 0`, sample 400) -> `uni_label_arms.py` -> `uni_analyse.py`. Result in the root change log (the drug prior is worth more than it costs at this label budget).

(2026-12-15) `selection_bias.py`: offline test of the production fit (`learning/policy_fit`) on a sample campaign's buffer: five fit variants judged on the next round's random slice by importance sampling; see `EXPERIMENTS.md` 3.8.
