#!/usr/bin/env bash
# E2 — Curriculum × AOE factorial (PREREG addendum A2, locked db7d77e).
# Stage 3 cells = the existing std_sp_full_s0-4 / abl_sp_full_s0-4 runs
# (stage 0 == 3, identical trainer); ONLY stages 1-2 are trained here.
# Wave 1: stage 1 x {std, abl} x seeds 0-4  (GPU0=std, GPU1=abl, 5-way each)
# Wave 2: stage 2 x {std, abl} x seeds 0-4
# Wave 3: BC+PPO fine-tune (letter promise) + abl->std transfer arm (A2).
set -u
cd "$(dirname "$0")/.."
OUT=results/rerun_20260804
PY=venv/bin/python
COMMON="--total_timesteps 5000000 --eval_interval 100000 --eval_episodes 500 --device cuda --training_mode self_play --obs_mode full"
STD_ABL_S0=results/rerun_20260804/abl_sp_full_s0/checkpoints/ckpt_final.pt

declare -a NAMES PIDS
launch() { # gpu name args...
  local gpu=$1 name=$2; shift 2
  mkdir -p "$OUT/$name"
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

echo "=== E2 wave 1: stage 1 (launched $(date '+%F %T')) ==="
for s in 0 1 2 3 4; do
  launch 0 "e2_std_stage1_s$s" $COMMON --env_mode standard     --curriculum_stage 1 --seed "$s"
  launch 1 "e2_abl_stage1_s$s" $COMMON --env_mode aoe_ablation --curriculum_stage 1 --seed "$s"
done
wave_wait; W1=$?

echo "=== E2 wave 2: stage 2 (launched $(date '+%F %T')) ==="
for s in 0 1 2 3 4; do
  launch 0 "e2_std_stage2_s$s" $COMMON --env_mode standard     --curriculum_stage 2 --seed "$s"
  launch 1 "e2_abl_stage2_s$s" $COMMON --env_mode aoe_ablation --curriculum_stage 2 --seed "$s"
done
wave_wait; W2=$?

echo "=== E2 wave 3: BC+PPO + transfer arm (launched $(date '+%F %T')) ==="
launch 0 "bcppo_s0" $COMMON --env_mode standard --seed 0 \
    --init_from results/bc/bc_ava.pt
launch 1 "transfer_abl2std_s0" $COMMON --env_mode standard --seed 0 \
    --init_from "$STD_ABL_S0"
wave_wait; W3=$?

echo "E2 orchestrator complete: waves rc = $W1 $W2 $W3 ($(date '+%F %T'))"
