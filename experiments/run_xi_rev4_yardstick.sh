#!/usr/bin/env bash
# A3-S rev4 artifact defense — replicate the top rungs with the PPO champion
# as the yardstick. If a strong harvester plays moves a weak yardstick cannot
# cash in, Xi_choice is understated at the top of the ladder and would mimic
# the local-optimum caveat. Rung ORDER must survive the yardstick swap.
# Deviation from the locked text (logged in A7): run on the FULL 2,000-state
# bank rather than a 504 subset — same seed, so the bank is identical to the
# main ladder and the comparison is exactly paired.
set -u
cd "$(dirname "$0")/.."
CK=results/rerun_20260804/std_sp_full_s0/checkpoints
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
venv/bin/python -u xi_measure.py --ladder \
  --rungs "ava_greedy,mcts:800,ppo:$CK/ckpt_final.pt" \
  --reference ppo --champion "$CK/ckpt_final.pt" \
  --n_states 2000 --K 48 --workers 36 --seed 11 \
  --out_dir results/xi_ladder_rev4_ppoyard
echo "YARDSTICK-REPLICATION-COMPLETE $(date '+%F %T')"
