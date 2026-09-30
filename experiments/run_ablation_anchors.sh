#!/usr/bin/env bash
# R3's explicit request: baselines evaluated INSIDE the ablation environment, so
# the ablation cell is not compared against an empty reference. Protocol v2.
#   row A: MCTS (benchmark config) + AVA + AVA, n=300, 50 shards
#   row B: AVA + Random + Random, n=996 (cheap, single process)
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
OUT=results/rerun_20260804/ablation_anchors
JOBS=$OUT/jobs.txt
mkdir -p "$OUT"; : > "$JOBS"
V2="--rotate_seats --paired_decks --eval_greedy --game_log --device cpu --env_mode aoe_ablation"
for ((k=0;k<50;k++)); do
  d=$OUT/mcts_v_ava2/shard_$k
  echo "mkdir -p $d && $PY -u evaluate.py --agents mcts ava ava --mcts_sims 200 --mcts_depth 100 $V2 --seed $k --n_games 6 --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
done
d=$OUT/ava_v_random2
echo "mkdir -p $d && $PY -u evaluate.py --agents ava random random $V2 --seed 0 --n_games 996 --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
echo "ablation-anchors: $(wc -l < "$JOBS") jobs ($(date '+%F %T'))"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
xargs -P 26 -I{} -a "$JOBS" bash -c '{}'
echo "ABLATION-ANCHORS-COMPLETE $(date '+%F %T')"
