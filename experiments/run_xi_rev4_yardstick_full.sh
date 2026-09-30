#!/usr/bin/env bash
# A3-S rev4 artifact defense, decisive version.
# The first replication covered only the TOP rung, so it could check rung order
# but not the quantity actually at issue: the slope beta_A inside the MCTS
# ladder. Raw magnitudes cannot be compared across yardsticks (the PPO yardstick
# runs at ~57% of the AVA yardstick's scale), so the question has to be settled
# by refitting the slope ON the strong yardstick. mcts:800 is already measured;
# this fills in 50/100/300 on the identical 2,000-state bank and CRN stream.
set -u
cd "$(dirname "$0")/.."
CK=results/rerun_20260804/std_sp_full_s0/checkpoints
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
venv/bin/python -u xi_measure.py --ladder \
  --rungs "mcts:50,mcts:100,mcts:300" \
  --reference ppo --champion "$CK/ckpt_final.pt" \
  --n_states 2000 --K 48 --workers 48 --seed 11 \
  --out_dir results/xi_ladder_rev4_ppoyard
echo "YARDSTICK-FULL-COMPLETE $(date '+%F %T')"
