#!/usr/bin/env bash
# Round-robin re-measurement under Protocol v2 (revision plan v3, P0-4) +
# AVA stage-1/2 qualification smokes (P0-8).
#
# Protocol v2: --rotate_seats --paired_decks --eval_greedy --game_log,
# n = 996 (166 decks x 6 seatings) for round-robin rows, 300 for smokes.
# Same row compositions as run_roundrobin.sh for continuity with the
# fixed-seat numbers; the unified matrix convention (A+B+B both ways)
# lands after the preregistration addendum is locked.
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
STD=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt
ABL=results/rerun_20260804/abl_sp_full_s0/checkpoints/ckpt_final.pt
OUT=results/rerun_20260804/roundrobin_v2
V2="--rotate_seats --paired_decks --eval_greedy --game_log --seed 0 --device cpu"

mkdir -p "$OUT"
declare -a PIDS

run_row () {  # name, extra args...
  local name=$1; shift
  mkdir -p "$OUT/$name"
  nohup $PY -u evaluate.py "$@" --out_dir "$OUT/$name" \
      > "$OUT/$name/stdout.log" 2>&1 &
  PIDS+=("$!")
  echo "launched $name (pid ${PIDS[-1]})"
}

run_row ppo_vs_ava2   --agents ppo ava ava   --checkpoint "$STD" --n_games 996 $V2
run_row ppo_vs_bc2    --agents ppo bc bc     --checkpoint "$STD" --n_games 996 $V2
run_row bc_vs_ava2    --agents bc ava ava    --n_games 996 $V2
run_row ppo_vs_ablppo --agents ppo ppo2 random --checkpoint "$STD" \
                      --checkpoint2 "$ABL" --n_games 996 $V2
run_row ava_stage1_smoke --agents ava random random --curriculum_stage 1 \
                      --n_games 300 $V2
run_row ava_stage2_smoke --agents ava random random --curriculum_stage 2 \
                      --n_games 300 $V2

echo "waiting on ${#PIDS[@]} rows..."
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
echo "all rows done (fail=$FAIL)"
