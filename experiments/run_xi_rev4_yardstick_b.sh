#!/usr/bin/env bash
# A3-S rev4 — ladder B (training path) under the PPO-champion yardstick.
# The MCTS-ladder refit showed beta_A's null was a yardstick artifact
# (+0.006 p=.71 under AVA -> +0.032 p=.002 under the champion), so beta_B's
# null is under the same suspicion and must be refit the same way.
# ppo:ckpt_final is already measured under this yardstick; fill the rest.
# Caveat logged in A7: the top rung equals the yardstick itself (self-
# similarity bias risk) — the within-ladder slope is the quantity of interest.
set -u
cd "$(dirname "$0")/.."
CK=results/rerun_20260804/std_sp_full_s0/checkpoints
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
venv/bin/python -u xi_measure.py --ladder \
  --rungs "ppo:$CK/ckpt_00507904.pt,ppo:$CK/ckpt_01507328.pt,ppo:$CK/ckpt_02506752.pt" \
  --reference ppo --champion "$CK/ckpt_final.pt" \
  --n_states 2000 --K 48 --workers 48 --seed 11 \
  --out_dir results/xi_ladder_rev4_ppoyard
echo "YARDSTICK-B-COMPLETE $(date '+%F %T')"
