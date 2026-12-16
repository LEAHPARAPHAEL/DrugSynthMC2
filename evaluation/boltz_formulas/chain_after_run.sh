#!/bin/bash
# After the campaign process PID has ended: select molecules, run Boltz-2 on them (wall cap WALL seconds), then AiZynthFinder on the promising ones.
# bash chain_after_run.sh PID RUN OUT_DIR WALL
cd /home/raph/dsmc
PID=$1; RUN=$2; OUT=$3; WALL=${4:-19800}
while kill -0 $PID 2>/dev/null; do sleep 15; done
echo "$(date) campaign ended, selecting"
PYTHONPATH=. .venv/bin/python evaluation/boltz_formulas/select_for_boltz.py $RUN $OUT 70 8x5 0.7
echo "$(date) Boltz-2 starts (cap $WALL s)"
PYTHONPATH=. timeout $WALL .venv/bin/python evaluation/boltz_formulas/boltz_chunks.py $OUT/selected.csv $OUT/boltz2.csv 4 1000 $OUT/boltz
echo "$(date) Boltz-2 ended ($(( $(wc -l < $OUT/boltz2.csv) - 1 )) molecules), AiZynthFinder on the promising ones"
PYTHONPATH=. timeout 7200 .venv/bin/python evaluation/boltz_formulas/az_after_boltz.py $OUT/selected.csv $OUT/boltz2.csv $OUT/az.csv 0.3
echo "$(date) all done"
