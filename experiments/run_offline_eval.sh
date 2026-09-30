#!/usr/bin/env bash
# Final self-play policies against two Random players (Supplementary Table S12).
# Reconstructed command: the original launcher was not kept. Each policy is
# evaluated greedily in the environment it was trained in, over 1,000 games with
# the policy in seat 0 (the engine draws the Governor at random in each game).
set -euo pipefail
cd "$(dirname "$0")/.."
R=results/rerun_20260804
for arm in std abl; do
  mode=standard; [ $arm = abl ] && mode=aoe_ablation
  for s in 0 1 2 3 4; do
    venv/bin/python evaluate.py --agents ppo random random \
      --checkpoint $R/${arm}_sp_full_s$s/checkpoints/ckpt_final.pt \
      --env_mode $mode --n_games 1000 --eval_greedy --device cpu \
      --out_dir $R/${arm}_sp_full_s$s/offline_eval
  done
done
