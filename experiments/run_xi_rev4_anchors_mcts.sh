#!/usr/bin/env bash
# A3-S rev4 secondary — MCTS rung strength on the common axis.
# E1 already anchors sims 50 (0.521) and 800 (0.986) vs 2x AVA; this fills in
# 100 and 300. n=96 (16 decks x 6 permutations), Protocol v2, depth inf.
# Waits on the E1 gate cell's own artifacts (never on a pgrep pattern).
set -u
cd "$(dirname "$0")/.."
until [ "$(ls results/rerun_20260804/e1_mcts_study/b3200_dNone/shard_*/eval_*.json 2>/dev/null | wc -l)" -ge 50 ]; do sleep 300; done
echo "[anchors-mcts] gate cell complete, starting $(date '+%F %T')"
OUT=results/xi_ladder_rev4/anchors_mcts
JOBS=$OUT/jobs.txt
mkdir -p "$OUT"; : > "$JOBS"
for sims in 100 300; do
  for k in 0 1 2 3; do
    d=$OUT/sims${sims}_shard$k
    echo "mkdir -p $d && venv/bin/python -u evaluate.py --agents mcts ava ava --mcts_sims $sims --mcts_depth 0 --n_games 24 --seed $k --rotate_seats --paired_decks --eval_greedy --device cpu --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
  done
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
xargs -P 8 -I{} -a "$JOBS" bash -c '{}'
echo "ANCHORS-MCTS-COMPLETE $(date '+%F %T')"
