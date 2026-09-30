#!/usr/bin/env bash
# E2 waves 2-3 relaunch with TRAINER THREAD PINNING (2026-08-06 22:3x).
# Wave 2 of the original orchestrator ran torch with unpinned intra-op
# threads: 10 trainers x ~7 cores on top of the E1 queue drove load to ~300.
# Killed ~10 min in and relaunched here with OMP/MKL=4 per trainer.
# Wave 1 (stage 1) completed cleanly before this (all exit_code 0).
set -u
cd "$(dirname "$0")/.."
OUT=results/rerun_20260804
PY=venv/bin/python
COMMON="--total_timesteps 5000000 --eval_interval 100000 --eval_episodes 500 --device cuda --training_mode self_play --obs_mode full"
ABL_S0=results/rerun_20260804/abl_sp_full_s0/checkpoints/ckpt_final.pt

declare -a NAMES PIDS
launch() { # gpu name args...
  local gpu=$1 name=$2; shift 2
  mkdir -p "$OUT/$name"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  CUDA_VISIBLE_DEVICES=$gpu nohup $PY -u train_ppo.py "$@" \
      --out_dir "$OUT/$name" > "$OUT/$name/stdout.log" 2>&1 &
  NAMES+=("$name"); PIDS+=("$!")
  echo "[launch][gpu$gpu] $name pid=$!"
}
wave_wait() {
  local rc_all=0
  for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}"; rc=$?
    echo "$rc" > "$OUT/${NAMES[$i]}/exit_code"
    echo "[done] ${NAMES[$i]} rc=$rc"
    [ "$rc" -ne 0 ] && rc_all=1
  done
  NAMES=(); PIDS=()
  return $rc_all
}

echo "=== E2 wave 2: stage 2, pinned threads (relaunched $(date '+%F %T')) ==="
for s in 0 1 2 3 4; do
  launch 0 "e2_std_stage2_s$s" $COMMON --env_mode standard     --curriculum_stage 2 --seed "$s"
  launch 1 "e2_abl_stage2_s$s" $COMMON --env_mode aoe_ablation --curriculum_stage 2 --seed "$s"
done
wave_wait; W2=$?

echo "=== E2 wave 3: BC+PPO + transfer arm ($(date '+%F %T')) ==="
launch 0 "bcppo_s0" $COMMON --env_mode standard --seed 0 \
    --init_from results/bc/bc_ava.pt
launch 1 "transfer_abl2std_s0" $COMMON --env_mode standard --seed 0 \
    --init_from "$ABL_S0"
wave_wait; W3=$?

echo "E2 waves 2-3 complete: rc = $W2 $W3 ($(date '+%F %T'))"
