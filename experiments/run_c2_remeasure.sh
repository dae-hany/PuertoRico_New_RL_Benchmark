#!/usr/bin/env bash
# C2 re-measurement — the policy-representation challenge, on corrected code.
#
# Design (win-rate primary, Protocol v2): standard env, self-play, 5 seeds x
#   {full observation, opponent-masked observation (--obs_mode self_only)}.
# The full-observation arm already exists as std_sp_full_s0..s4, so only the
# masked arm is trained here; seed 0 also exists (std_sp_selfonly_s0, rc=0), so
# this fills seeds 1-4. Masking zeroes the opponents' player blocks and leaves
# global + own dims, holding the observation dimension at 293 — the network,
# action space, and every hyperparameter are identical across arms, so the only
# difference is whether the agent can see the state it needs to estimate Xi.
#
# Prediction (registered before evaluation, deviation log A7): if estimating Xi
# requires opponent state, the masked arm underperforms the full arm against a
# common opponent. Under the old defective code this contrast was confounded by
# the self-play failure; that confound is gone.
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
OUT=results/rerun_20260804
COMMON="--total_timesteps 5000000 --eval_interval 250000 --eval_episodes 300 \
--device cuda --env_mode standard --obs_mode self_only"
for s in 1 2 3 4; do
  d=$OUT/std_sp_selfonly_s$s
  mkdir -p "$d"
  gpu=$(( s % 2 ))
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$gpu \
    nohup $PY -u train_ppo.py $COMMON --seed "$s" --out_dir "$d" \
    > "$d/stdout.log" 2>&1 &
  echo "[launch] selfonly_s$s pid=$! gpu=$gpu"
done
wait
echo "C2-TRAIN-COMPLETE $(date '+%F %T')"
# common-opponent evaluation, Protocol v2 (masked policies must be evaluated
# under the same observation mode they were trained with)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 0 1 2 3 4; do
  d=$OUT/std_sp_selfonly_s$s/eval_common_ava
  mkdir -p "$d"
  $PY -u evaluate.py --agents ppo ava ava \
     --checkpoint "$OUT/std_sp_selfonly_s$s/checkpoints/ckpt_final.pt" \
     --obs_mode self_only --n_games 996 --seed 0 --rotate_seats --paired_decks \
     --eval_greedy --game_log --device cpu --out_dir "$d" > "$d/stdout.log" 2>&1 &
done
wait
echo "C2-COMPLETE $(date '+%F %T')"
