#!/usr/bin/env bash
# Final cross-play matrix (A5): every agent under Protocol v2, one convention.
#
# Convention (preregistered): pairwise rows are A + B + B in BOTH directions,
# n=996 (MCTS rows n=300 for cost). Ratings are fitted afterwards from the
# per-game JSONL of every row, so each row must be logged.
#
# Pool: random, ava, bc, bc+ppo, champion (std s0), ablation-trained,
#       transfer (abl->std), trade_building, best response, league gen finals.
# MCTS stays at the benchmark configuration (sims 200, depth 100) — the
# baseline-identity clause forbids substituting a diagnosis variant.
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
R=results/rerun_20260804
OUT=$R/final_matrix
JOBS=$OUT/jobs.txt
CAP=${MATRIX_CAP:-8}
mkdir -p "$OUT"; : > "$JOBS"
V2="--rotate_seats --paired_decks --eval_greedy --game_log --device cpu --seed 0"

CHAMP=$R/std_sp_full_s0/checkpoints/ckpt_final.pt
ABL=$R/abl_sp_full_s0/checkpoints/ckpt_final.pt
TRANSFER=$R/transfer_abl2std_s0/checkpoints/ckpt_final.pt
BCPPO=$R/bcppo_s0/checkpoints/ckpt_final.pt
BR=$R/br_ft_s0/checkpoints/ckpt_final.pt
BCCK=results/bc/bc_ava.pt

# name|token_A|ckpt_A|token_B|ckpt_B|n   (row = A + B + B)
rows=(
  "champ_v_ava|ppo|$CHAMP|ava||996"
  "champ_v_bc|ppo|$CHAMP|bc|$BCCK|996"
  "champ_v_abl|ppo|$CHAMP|ppo2|$ABL|996"
  "champ_v_transfer|ppo|$CHAMP|ppo2|$TRANSFER|996"
  "champ_v_bcppo|ppo|$CHAMP|ppo2|$BCPPO|996"
  "champ_v_br|ppo|$CHAMP|ppo2|$BR|996"
  "champ_v_random|ppo|$CHAMP|random||996"
  "br_v_champ|ppo|$BR|ppo2|$CHAMP|996"
  "br_v_ava|ppo|$BR|ava||996"
  "abl_v_ava|ppo|$ABL|ava||996"
  "transfer_v_ava|ppo|$TRANSFER|ava||996"
  "bcppo_v_ava|ppo|$BCPPO|ava||996"
  "bc_v_ava|bc|$BCCK|ava||996"
  "ava_v_random|ava||random||996"
  "bc_v_random|bc|$BCCK|random||996"
  "champ_v_mcts|ppo|$CHAMP|mcts||300"
  "br_v_mcts|ppo|$BR|mcts||300"
  "mcts_v_ava|mcts||ava||300"
)
# league generation finals (added if present)
for gen in 1 2 3; do
  for s in 0 1 2; do
    ck=$R/league/gen${gen}_s${s}/checkpoints/ckpt_final.pt
    [ -f "$ck" ] || continue
    rows+=("leaguegen${gen}s${s}_v_champ|ppo|$ck|ppo2|$CHAMP|996")
    rows+=("leaguegen${gen}s${s}_v_ava|ppo|$ck|ava||996")
  done
done

for row in "${rows[@]}"; do
  IFS='|' read -r name ta cka tb ckb n <<< "$row"
  d="$OUT/$name"
  [ -n "$(ls "$d"/eval_*.json 2>/dev/null)" ] && continue
  args="--agents $ta $tb $tb --n_games $n $V2"
  [ -n "$cka" ] && { [ "$ta" = "bc" ] && args="$args --checkpoint_bc $cka" || args="$args --checkpoint $cka"; }
  [ -n "$ckb" ] && { [ "$tb" = "bc" ] && args="$args --checkpoint_bc $ckb" || args="$args --checkpoint2 $ckb"; }
  echo "mkdir -p $d && $PY -u evaluate.py $args --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
done

N=$(wc -l < "$JOBS")
echo "final-matrix queue: $N rows, concurrency $CAP ($(date '+%F %T'))"
[ "$N" -eq 0 ] && { echo "MATRIX-COMPLETE (nothing to do)"; exit 0; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
xargs -P "$CAP" -I{} -a "$JOBS" bash -c '{}'
echo "MATRIX-COMPLETE $(date '+%F %T')"
