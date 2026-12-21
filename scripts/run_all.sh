#!/usr/bin/env bash
# Run the 2x2 (+ the full-label upper bound) on ds04. Run it inside tmux so it survives logout:
#   tmux new -s ssl_al
#   bash scripts/run_all.sh                       # everything: (1)(2)(3)(4) + upper bound, seed 0
#   TRAINS=supervised bash scripts/run_all.sh     # only (1)(2) + upper bound
#   TRAINS=fixmatch FULL=0 bash scripts/run_all.sh   # only (3)(4)
#   ITERS=32768 bash scripts/run_all.sh            # half the steps (about half the time)
#   SEEDS="0 1 2" bash scripts/run_all.sh          # more seeds
#   PLOT=0 ...                                     # skip the final plot (several machines sharing one home)
# Everyone splitting the work must use the same ITERS and SEEDS, or the cells are not comparable.
# Re-running the same command skips finished rounds and resumes an interrupted one.
set -euo pipefail
cd "$(dirname "$0")/.."
ITERS=${ITERS:-65536}
SEEDS=${SEEDS:-0}
TRAINS=${TRAINS:-"fixmatch supervised"}
FULL=${FULL:-1}            # 1 = also train the supervised upper bound on all 50,000 labels
PLOT=${PLOT:-1}            # 1 = run scripts/plot_results.py at the end
mkdir -p logs
for seed in $SEEDS; do
  for train in $TRAINS; do
    # random runs first so that the shared round 0 (250 labels) is trained once and then reused
    # by the entropy cell of the same train method
    for query in random entropy; do
      python scripts/run_cell.py --train "$train" --query "$query" --seed "$seed" --iters "$ITERS" "$@" \
        2>&1 | tee -a "logs/${train}_${query}_seed${seed}.log"
    done
  done
done
if [ "$FULL" = "1" ]; then
  python scripts/run_cell.py --full-label --seed 0 --iters "$ITERS" "$@" 2>&1 | tee -a logs/supervised_full_seed0.log
fi
if [ "$PLOT" = "1" ]; then
  python scripts/plot_results.py
fi
