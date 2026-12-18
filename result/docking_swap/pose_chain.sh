#!/bin/bash
# runs the pose-generator swap in the order that gives the HER2 vs CDK6 comparison first
export PATH=$HOME/.cache/dsmc-benchmark/env-dock/bin:$HOME/.cache/dsmc-benchmark/bin:$PATH
export PYTHONPATH=.
for p in her2 cdk6 egfr; do
  for e in gnina vina; do
    .venv/bin/python evaluation/docking_audit/pose_swap.py run $e $p
  done
done
echo CHAIN-DONE
