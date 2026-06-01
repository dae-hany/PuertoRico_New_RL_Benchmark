#!/bin/bash
# =============================================================================
# AOE-Ablation Experiment: naive self-play PPO, 5 seeds
#
# Tests the hypothesis: "Role selection (AOE) amplifies non-stationarity,
# causing naive self-play PPO to fail. Removing AOE should allow PPO to learn."
#
# Trains 5 seeds of self-play PPO in the AOE-ablated environment
# (where only the role selector performs the phase action).
# =============================================================================

set -e

TOTAL_STEPS=5000000
EVAL_INTERVAL=50000
EVAL_EPISODES=200
CKPT_INTERVAL=500000
NUM_ENVS=8

echo "=============================================="
echo " AOE-Ablation Self-Play PPO Experiment"
echo " Seeds: 0, 1, 2, 3, 4"
echo " Total steps per seed: ${TOTAL_STEPS}"
echo "=============================================="

for SEED in 0 1 2 3 4; do
    OUT_DIR="results/aoe_ablation_selfplay_seed${SEED}"
    echo ""
    echo "=== Seed ${SEED} → ${OUT_DIR} ==="
    echo ""

    venv/bin/python train_ppo.py \
        --env_mode aoe_ablation \
        --training_mode self_play \
        --total_timesteps ${TOTAL_STEPS} \
        --seed ${SEED} \
        --out_dir "${OUT_DIR}" \
        --eval_interval ${EVAL_INTERVAL} \
        --eval_episodes ${EVAL_EPISODES} \
        --ckpt_interval ${CKPT_INTERVAL} \
        --num_envs ${NUM_ENVS} \
        --obs_mode full

    echo ""
    echo "=== Seed ${SEED} complete ==="
done

echo ""
echo "=============================================="
echo " All 5 seeds complete."
echo " Results in: results/aoe_ablation_selfplay_seed*/"
echo "=============================================="

# Run evaluation for each seed's final checkpoint
echo ""
echo "=== Running post-training evaluations ==="
for SEED in 0 1 2 3 4; do
    CKPT="results/aoe_ablation_selfplay_seed${SEED}/checkpoints/ckpt_final.pt"
    if [ -f "${CKPT}" ]; then
        echo "Evaluating seed ${SEED}..."
        venv/bin/python evaluate.py \
            --checkpoint "${CKPT}" \
            --agents ppo random random \
            --n_games 1000 \
            --env_mode aoe_ablation \
            --out_dir "results/aoe_ablation_selfplay_seed${SEED}" \
            --log_roles
    else
        echo "WARNING: Checkpoint not found for seed ${SEED}: ${CKPT}"
    fi
done

echo ""
echo "=============================================="
echo " Experiment complete!"
echo "=============================================="
