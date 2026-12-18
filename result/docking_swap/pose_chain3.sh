#!/bin/bash
# PARP1 only (ESR1 pocket clashes with 76 % of the benchmark ligands): GNINA poses, then CPU Vina poses, benchmark molecules only
export PATH=$HOME/.cache/dsmc-benchmark/env-dock/bin:$HOME/.cache/dsmc-benchmark/bin:$PATH
export PYTHONPATH=.
while kill -0 351496 2>/dev/null; do sleep 10; done
for e in gnina vina; do
  .venv/bin/python evaluation/docking_audit/pose_swap.py run $e parp1:bench
done
echo CHAIN-DONE
