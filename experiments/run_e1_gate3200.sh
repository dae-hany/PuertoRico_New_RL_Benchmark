#!/usr/bin/env bash
# E1 gate cell (A1, locked): sims=3200, depth=inf, fired 2026-08-07 06:5x
# (PPO Wilson upper at (800,inf) = 0.309 < 0.75). Protocol v2 unchanged:
# paired decks, 50 shards x 1 deck (6 games), ~48h wall at ~60 cores.
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
STD=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt
OUT=results/rerun_20260804/e1_mcts_study/b3200_dNone
JOBS=$OUT/jobs.txt
mkdir -p "$OUT"; : > "$JOBS"
for ((k=0; k<50; k++)); do
  d="$OUT/shard_$k"
  echo "mkdir -p $d && $PY -u evaluate.py --agents ppo mcts ava --checkpoint $STD --mcts_sims 3200 --mcts_depth 0 --rotate_seats --paired_decks --eval_greedy --game_log --device cpu --seed $k --n_games 6 --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
done
echo "gate-3200 queue: $(wc -l < "$JOBS") shards ($(date '+%F %T'))"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
xargs -P 50 -I{} -a "$JOBS" bash -c '{}'
echo "gate-3200 complete ($(date '+%F %T'))"
