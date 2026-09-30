#!/usr/bin/env bash
# Re-measure how the AOE ablation changes game length and winning score.
# Same arguments as the 2026-09-16 audit (paper/audit_20260916/RB/k3_summary.json).
set -u
cd .
M=analysis/ablation_effect
COMMON="--rotate_seats --paired_decks --eval_greedy --game_log --device cpu --seed 0 --n_games 600"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
run() {  # name, env_mode, agents..., [--checkpoint path]
  name=$1; shift; mode=$1; shift
  mkdir -p $M/$name
  git rev-parse HEAD > $M/$name/COMMIT
  venv/bin/python evaluate.py "$@" --env_mode $mode $COMMON --out_dir $M/$name > $M/$name/log.txt 2>&1 \
    && touch $M/$name/DONE || touch $M/$name/FAILED
}
run ava3_std standard --agents ava ava ava &
run ava3_abl aoe_ablation --agents ava ava ava &
run ppo3_std_s0 standard --agents ppo ppo ppo --checkpoint results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt &
run ppo3_abl_s0 aoe_ablation --agents ppo ppo ppo --checkpoint results/rerun_20260804/abl_sp_full_s0/checkpoints/ckpt_final.pt &
wait
touch $M/ALL_DONE
