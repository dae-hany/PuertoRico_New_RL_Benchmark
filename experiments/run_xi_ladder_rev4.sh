#!/usr/bin/env bash
# A3-S rev4 — same-algorithm strength ladders (locked 1679ea4, before results).
#   A. search budget : mcts:{50,100,300,800}   (primary endpoint beta_A)
#   B. training path : std_sp_full_s0 @ {0.5,1.5,2.5,5.0}M  (primary beta_B)
#   C. dissociation  : abl-trained champion
# Shared 2,000-state stage-3 bank (seed 11), yardstick fixed at AVA-greedy,
# K=48, one CRN stream for every rung. Cheap connector rungs run first so the
# Craftsman placebo gate (== 0 exactly) is checked before the expensive ones.
set -u
cd "$(dirname "$0")/.."
CK=results/rerun_20260804/std_sp_full_s0/checkpoints
ABL=results/rerun_20260804/abl_sp_full_s0/checkpoints/ckpt_final.pt
RUNGS="random,ava_greedy"
RUNGS="$RUNGS,mcts:50,mcts:100,mcts:300,mcts:800"
RUNGS="$RUNGS,ppo:$CK/ckpt_00507904.pt,ppo:$CK/ckpt_01507328.pt"
RUNGS="$RUNGS,ppo:$CK/ckpt_02506752.pt,ppo:$CK/ckpt_final.pt"
RUNGS="$RUNGS,ppo:$ABL"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
venv/bin/python -u xi_measure.py --ladder --rungs "$RUNGS" \
  --reference ava_greedy --n_states 2000 --K 48 --workers 36 --seed 11 \
  --out_dir results/xi_ladder_rev4
echo "LADDER-REV4-COMPLETE $(date '+%F %T')"
