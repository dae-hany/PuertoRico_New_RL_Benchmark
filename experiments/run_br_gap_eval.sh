#!/usr/bin/env bash
# E5 best-response gap evaluation (PREREG addendum A5, deviation log A7).
# BR policy (seat 0) vs two frozen champions, Protocol v2, n=996, 2 BR seeds.
# Verdict: >=0.40 exploit found / <=0.36 none at this budget / else inconclusive.
#
# Subject = br_ft_s* : the champion-warm-started runs with BR hyperparameters
# (--ent_coef 0 --lr 1e-4). The two earlier attempts are NOT the registered
# subject and are reported as side results: br_vs_champion_s* (scratch, win
# rate 0.000 — no reward signal to bootstrap from) and br_warm_s* (warm start
# under self-play hyperparameters, collapsed).
#
# Waits on the runs' own final checkpoints — never on a pgrep pattern.
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
CHAMP=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt
until [ -f results/rerun_20260804/br_ft_s0/checkpoints/ckpt_final.pt ] \
   && [ -f results/rerun_20260804/br_ft_s1/checkpoints/ckpt_final.pt ]; do
  sleep 120
done
echo "[br-gap] both BR runs finished, evaluating $(date '+%F %T')"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 0 1; do
  d=results/rerun_20260804/br_ft_s$s/br_gap_eval
  mkdir -p "$d"
  $PY -u evaluate.py --agents ppo ppo2 ppo2 \
      --checkpoint "results/rerun_20260804/br_ft_s$s/checkpoints/ckpt_final.pt" \
      --checkpoint2 "$CHAMP" --n_games 996 --seed 0 --rotate_seats --paired_decks \
      --eval_greedy --game_log --device cpu --out_dir "$d" > "$d/stdout.log" 2>&1 &
done
wait
echo "BR-GAP-COMPLETE $(date '+%F %T')"
