#!/usr/bin/env bash
# E2 evaluation pass (A2, locked db7d77e). Idempotent: run any time; only
# evaluates finished training runs (exit_code == 0) whose eval is missing.
#  1. Common-opponent endpoint: final ckpt vs 2xAVA in the STANDARD stage env,
#     Protocol v2, n=996  ->  <run>/eval_common_ava/
#  2. Cross-play (descriptive, matched seeds): std_sX vs abl_sX + AVA third
#     seat, both stage envs (standard + ablation), n=996
#     -> results/rerun_20260804/e2_crossplay/stage<S>_s<X>_<env>/
# Stage-3 rows reuse std_sp_full_s*/abl_sp_full_s* runs.
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
OUT=results/rerun_20260804
CAP=${E2EVAL_CAP:-6}
JOBS=$OUT/e2_eval_jobs.txt
: > "$JOBS"
V2="--rotate_seats --paired_decks --eval_greedy --game_log --device cpu --seed 0"

ck() { echo "$OUT/$1/checkpoints/ckpt_final.pt"; }
done_run() { [ -f "$OUT/$1/exit_code" ] && [ "$(cat "$OUT/$1/exit_code")" = "0" ]; }

emit() { # out_dir, args...
  local d=$1; shift
  [ -n "$(ls "$d"/eval_*.json 2>/dev/null)" ] && return
  echo "mkdir -p $d && $PY -u evaluate.py $* --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
}

run_name() { # stage seed kind(std|abl)
  local stage=$1 s=$2 kind=$3
  if [ "$stage" = 3 ]; then
    [ "$kind" = std ] && echo "std_sp_full_s$s" || echo "abl_sp_full_s$s"
  else
    echo "e2_${kind}_stage${stage}_s$s"
  fi
}

for stage in 1 2 3; do
  for s in 0 1 2 3 4; do
    STD_RUN=$(run_name "$stage" "$s" std)
    ABL_RUN=$(run_name "$stage" "$s" abl)
    # 1. common-opponent endpoint (each cell separately)
    for RUN in "$STD_RUN" "$ABL_RUN"; do
      done_run "$RUN" || continue
      emit "$OUT/$RUN/eval_common_ava" --agents ppo ava ava \
          --checkpoint "$(ck "$RUN")" --curriculum_stage "$stage" \
          --env_mode standard --n_games 996 $V2
    done
    # 2. matched-seed cross-play, both envs (needs both runs finished)
    if done_run "$STD_RUN" && done_run "$ABL_RUN"; then
      for envm in standard aoe_ablation; do
        emit "$OUT/e2_crossplay/stage${stage}_s${s}_${envm}" \
            --agents ppo ppo2 ava \
            --checkpoint "$(ck "$STD_RUN")" --checkpoint2 "$(ck "$ABL_RUN")" \
            --curriculum_stage "$stage" --env_mode "$envm" --n_games 996 $V2
      done
    fi
  done
done

N=$(wc -l < "$JOBS")
echo "e2-eval queue: $N jobs, concurrency $CAP ($(date '+%F %T'))"
[ "$N" -eq 0 ] && exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
xargs -P "$CAP" -I{} -a "$JOBS" bash -c '{}'
echo "e2-eval queue complete ($(date '+%F %T'))"
