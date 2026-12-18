#!/bin/bash
# after CPU Vina on CDK6 and the Vinardo run: Vinardo / minimize, then GNINA and CPU Vina poses, on the non-kinase controls (benchmark only)
export PATH=$HOME/.cache/dsmc-benchmark/env-dock/bin:$HOME/.cache/dsmc-benchmark/bin:$PATH
export PYTHONPATH=.
while kill -0 338952 2>/dev/null || kill -0 345237 2>/dev/null; do sleep 10; done
.venv/bin/python evaluation/docking_audit/minimize_scores.py run esr1 parp1
for e in gnina vina; do
  .venv/bin/python evaluation/docking_audit/pose_swap.py run $e esr1:bench parp1:bench
done
echo CHAIN-DONE
