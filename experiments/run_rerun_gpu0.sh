#!/usr/bin/env bash
# Rerun suite (PREREGISTRATION.md §3, commit a33df91)
# GPU0 — rows 1-5: standard env, self-play, full obs, seeds 0-4.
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
  CUDA_VISIBLE_DEVICES=0 nohup $PY -u train_ppo.py "$@" \
      --out_dir "$OUT/$name" > "$OUT/$name/stdout.log" 2>&1 &
  NAMES+=("$name"); PIDS+=("$!")
  echo "[launch] $name pid=$!"
}

for s in 0 1 2 3 4; do
  launch "std_sp_full_s$s" $COMMON \
      --training_mode self_play --env_mode standard --obs_mode full --seed "$s"
done

rc_all=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}"; rc=$?
  echo "$rc" > "$OUT/${NAMES[$i]}/exit_code"
  echo "[done] ${NAMES[$i]} rc=$rc"
  [ "$rc" -ne 0 ] && rc_all=1
done
echo "gpu0 batch complete rc_all=$rc_all"
exit $rc_all
