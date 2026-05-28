#!/bin/bash
# Waits for the main PPO training (PID 1784259) to finish,
# then launches all evaluations sequentially.
# RQ1 and RQ3-C1 run on CPU; RQ2 (MCTS) runs on CPU overnight.

CKPT="results/ppo_v2/checkpoints/ckpt_final.pt"
PYTHON="venv/bin/python"

echo "[$(date)] Waiting for PPO training (PID 1784259) to finish..."
while ps -p 1784259 > /dev/null 2>&1; do
    sleep 60
done
echo "[$(date)] PPO training done. Starting evaluations."

# RQ1: Learnability — PPO vs Random × 2, 1000 games
echo "[$(date)] RQ1: PPO vs Random×2 (1000 games)..."
$PYTHON evaluate.py \
    --checkpoint $CKPT \
    --agents ppo random random \
    --n_games 1000 \
    --device cpu \
    --out_dir results/rq1_learnability
echo "[$(date)] RQ1 done."

# RQ3-C1: Greedy comparison — PPO vs AVA vs Random, 1000 games + role logs
echo "[$(date)] RQ3-C1: PPO vs AVA vs Random (1000 games, log_roles)..."
$PYTHON evaluate.py \
    --checkpoint $CKPT \
    --agents ppo ava random \
    --n_games 1000 \
    --device cpu \
    --log_roles \
    --out_dir results/rq3_c1_greedy
echo "[$(date)] RQ3-C1 (ppo vs ava) done."

# RQ3-C1: AVA baseline — AVA vs Random × 2
echo "[$(date)] RQ3-C1: AVA vs Random×2 (1000 games, sanity check)..."
$PYTHON evaluate.py \
    --agents ava random random \
    --n_games 1000 \
    --device cpu \
    --log_roles \
    --out_dir results/rq3_c1_ava_baseline
echo "[$(date)] RQ3-C1 (ava baseline) done."

# RQ2: Strategic Difficulty — MCTS vs PPO vs Random, 200 games (slow, overnight)
echo "[$(date)] RQ2: MCTS vs PPO vs Random (200 games, sims=200, depth=100)..."
$PYTHON evaluate.py \
    --checkpoint $CKPT \
    --agents mcts ppo random \
    --n_games 200 \
    --mcts_sims 200 \
    --mcts_depth 100 \
    --device cpu \
    --out_dir results/rq2_difficulty
echo "[$(date)] RQ2 done."

echo "[$(date)] All evaluations complete."
