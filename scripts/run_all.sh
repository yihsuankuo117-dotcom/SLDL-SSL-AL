#!/usr/bin/env bash
# Run the whole 2x2 (+ the full-label upper bound) on ds04. Run it inside tmux so it survives logout:
#   tmux new -s ssl_al
#   bash scripts/run_all.sh                     # seed 0, 2**16 steps per round (same as Demo 1)
#   ITERS=32768 bash scripts/run_all.sh          # half the steps (about half the time)
#   SEEDS="0 1 2" bash scripts/run_all.sh        # more seeds
# Re-running the same command skips finished rounds and resumes an interrupted one.
set -euo pipefail
cd "$(dirname "$0")/.."
ITERS=${ITERS:-65536}
SEEDS=${SEEDS:-0}
mkdir -p logs
for seed in $SEEDS; do
  # FixMatch first: it is the slow part and the main result.  random runs first so that the
  # shared round 0 (250 labels) is trained once and then reused by the entropy cell.
  for train in fixmatch supervised; do
    for query in random entropy; do
      python scripts/run_cell.py --train "$train" --query "$query" --seed "$seed" --iters "$ITERS" "$@" \
        2>&1 | tee -a "logs/${train}_${query}_seed${seed}.log"
    done
  done
done
python scripts/run_cell.py --full-label --seed 0 --iters "$ITERS" "$@" 2>&1 | tee -a logs/supervised_full_seed0.log
python scripts/plot_results.py
