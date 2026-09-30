#!/usr/bin/env bash
# Retro sample-efficiency curves (A2 descriptive endpoint): every saved
# checkpoint of the 10 stage-3 runs, evaluated vs 2xAVA in the STANDARD env
# (common yardstick for std- and abl-trained policies), Protocol v2, n=300.
# ckpt_final.pt duplicates the last step checkpoint -> skipped.
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
CAP=${RETRO_CAP:-6}
JOBS=results/rerun_20260804/retro_jobs.txt
: > "$JOBS"

for run in std_sp_full_s0 std_sp_full_s1 std_sp_full_s2 std_sp_full_s3 std_sp_full_s4 \
           abl_sp_full_s0 abl_sp_full_s1 abl_sp_full_s2 abl_sp_full_s3 abl_sp_full_s4; do
  base=results/rerun_20260804/$run
  for ck in "$base"/checkpoints/ckpt_0*.pt; do
    step=$(basename "$ck" .pt); step=${step#ckpt_}
    d="$base/retro_vs_ava/step_$step"
    [ -n "$(ls "$d"/eval_*.json 2>/dev/null)" ] && continue
    echo "mkdir -p $d && $PY -u evaluate.py --agents ppo ava ava --checkpoint $ck --n_games 300 --seed 0 --rotate_seats --paired_decks --eval_greedy --game_log --device cpu --env_mode standard --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
  done
done

N=$(wc -l < "$JOBS")
echo "retro queue: $N jobs, concurrency $CAP ($(date '+%F %T'))"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
xargs -P "$CAP" -I{} -a "$JOBS" bash -c '{}'
echo "retro queue complete ($(date '+%F %T'))"
