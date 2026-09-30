#!/usr/bin/env bash
# Best response against a fixed pair of SP-PPO-0 copies (main §VI-B, §VII-F).
# Reconstructed from the arguments stored in the checkpoints. The reported
# configuration is "ft"; "scratch" and "warm" are the two failed configurations
# of Supplementary §11.
set -euo pipefail
cd "$(dirname "$0")/.."
CHAMP=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt
R=results/rerun_20260804
for s in 0 1; do
  # reported: warm start, learning rate 1e-4 (linear decay), no entropy bonus
  venv/bin/python train_ppo.py --training_mode fixed_ckpt --opponent_ckpt $CHAMP --init_from $CHAMP \
    --lr 1e-4 --ent_coef 0.0 --seed $s --out_dir $R/br_ft_s$s
  # failed 1: random initialization, default hyperparameters
  # venv/bin/python train_ppo.py --training_mode fixed_ckpt --opponent_ckpt $CHAMP --seed $s --out_dir $R/br_vs_champion_s$s
  # failed 2: warm start with the default learning rate and entropy bonus
  # venv/bin/python train_ppo.py --training_mode fixed_ckpt --opponent_ckpt $CHAMP --init_from $CHAMP --seed $s --out_dir $R/br_warm_s$s
done
