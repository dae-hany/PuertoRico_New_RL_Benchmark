#!/usr/bin/env bash
# A3-S rev4 secondary — common strength axis for the ladder rungs.
# Every harvester's win rate vs 2x AVA-greedy, standard env, Protocol v2,
# n=288 (48 decks x 6 seat permutations). MCTS rungs are anchored separately
# (E1 already holds sims 50 and 800; 100/300 wait for the gate cell to free
# the cores).
set -u
cd "$(dirname "$0")/.."
CK=results/rerun_20260804/std_sp_full_s0/checkpoints
OUT=results/xi_ladder_rev4/anchors
JOBS=$OUT/jobs.txt
mkdir -p "$OUT"; : > "$JOBS"
for spec in "std_00507904:$CK/ckpt_00507904.pt" "std_01507328:$CK/ckpt_01507328.pt" \
            "std_02506752:$CK/ckpt_02506752.pt" "std_final:$CK/ckpt_final.pt" \
            "abl_final:results/rerun_20260804/abl_sp_full_s0/checkpoints/ckpt_final.pt"; do
  name=${spec%%:*}; ckpt=${spec#*:}
  d=$OUT/$name
  echo "mkdir -p $d && venv/bin/python -u evaluate.py --agents ppo ava ava --checkpoint $ckpt --n_games 288 --seed 0 --rotate_seats --paired_decks --eval_greedy --device cpu --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
xargs -P 5 -I{} -a "$JOBS" bash -c '{}'
echo "ANCHORS-COMPLETE $(date '+%F %T')"
