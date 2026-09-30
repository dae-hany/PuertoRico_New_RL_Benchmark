#!/usr/bin/env bash
# E5 — PSRO-lite league (PREREG addendum A5). 3 generations x 3 seeds.
# Gen k trains a best response to the current population with PFSP sampling;
# gen k's finals join the population for gen k+1 (the PSRO outer loop).
# Learner sits in seat 0 during training (as in fixed_random); all published
# evaluation uses Protocol v2 seat rotation.
set -u
cd "$(dirname "$0")/.."
OUT=results/rerun_20260804/league
PY=venv/bin/python
COMMON="--total_timesteps 5000000 --eval_interval 250000 --eval_episodes 300 --device cuda --env_mode standard --obs_mode full --training_mode league"
CHAMP=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt
BC=results/bc/bc_ava.pt
mkdir -p "$OUT"

POOL="random,ava,ppo:$BC,ppo:$CHAMP"

for gen in 1 2 3; do
  echo "=== league gen $gen | pool: $POOL | $(date '+%F %T') ==="
  declare -a NAMES PIDS
  NAMES=(); PIDS=()
  for s in 0 1 2; do
    name="gen${gen}_s${s}"
    mkdir -p "$OUT/$name"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$((s % 2)) \
      nohup $PY -u train_ppo.py $COMMON --opponent_pool "$POOL" --seed "$s" \
      --out_dir "$OUT/$name" > "$OUT/$name/stdout.log" 2>&1 &
    NAMES+=("$name"); PIDS+=("$!")
    echo "[launch] $name pid=$! gpu=$((s % 2))"
  done
  for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}"; rc=$?
    echo "$rc" > "$OUT/${NAMES[$i]}/exit_code"
    echo "[done] ${NAMES[$i]} rc=$rc"
  done
  # PSRO outer loop: this generation's finals enter the population
  for s in 0 1 2; do
    POOL="$POOL,ppo:$OUT/gen${gen}_s${s}/checkpoints/ckpt_final.pt"
  done
done
echo "LEAGUE-COMPLETE $(date '+%F %T')"
