#!/usr/bin/env bash
# Rerun suite (PREREGISTRATION.md §3, commit a33df91)
# GPU1 batch 2 — rows 11-14 (single-seed pilots):
#   std fixed_random full s0 · std fixed_random self_only s0
#   std self_play self_only s0 · ablation fixed_random full s0
set -u
cd "$(dirname "$0")/.."
OUT=results/rerun_20260804
mkdir -p "$OUT"
PY=venv/bin/python
COMMON="--total_timesteps 5000000 --eval_interval 100000 --eval_episodes 500 --device cuda"

declare -a NAMES PIDS
launch() {
  local name=$1; shift
  mkdir -p "$OUT/$name"
  CUDA_VISIBLE_DEVICES=1 nohup $PY -u train_ppo.py "$@" \
      --out_dir "$OUT/$name" > "$OUT/$name/stdout.log" 2>&1 &
  NAMES+=("$name"); PIDS+=("$!")
  echo "[launch] $name pid=$!"
}

launch "std_fr_full_s0"     $COMMON --training_mode fixed_random --env_mode standard     --obs_mode full      --seed 0
launch "std_fr_selfonly_s0" $COMMON --training_mode fixed_random --env_mode standard     --obs_mode self_only --seed 0
launch "std_sp_selfonly_s0" $COMMON --training_mode self_play    --env_mode standard     --obs_mode self_only --seed 0
launch "abl_fr_full_s0"     $COMMON --training_mode fixed_random --env_mode aoe_ablation --obs_mode full      --seed 0

rc_all=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}"; rc=$?
  echo "$rc" > "$OUT/${NAMES[$i]}/exit_code"
  echo "[done] ${NAMES[$i]} rc=$rc"
  [ "$rc" -ne 0 ] && rc_all=1
done
echo "gpu1 batch2 complete rc_all=$rc_all"
exit $rc_all
