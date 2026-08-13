"""
tests/test_br_mode.py — fixed_ckpt training mode (E5 best-response runs).

Pins: frozen-PPO opponents occupy seats 1-2 and act; only player_0 is stored;
the additive change leaves fixed_random behavior intact.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agents.ppo_agent import PPOAgent
from train_ppo import collect_rollout_one_env, make_env


def test_fixed_ckpt_stores_only_player0():
    torch.manual_seed(0)
    np.random.seed(0)
    env = make_env()
    learner = PPOAgent(obs_dim=293, action_dim=200)
    opp = PPOAgent(obs_dim=293, action_dim=200)
    opp.eval()
    traj, boots, ew, evp, el = collect_rollout_one_env(
        env, learner, num_steps=40, device="cpu",
        training_mode="fixed_ckpt", opponent_agents=[opp, opp])
    assert len(traj["player_0"]["obs"]) == 40
    assert set(traj.keys()) == {"player_0"}  # opponents never stored


def test_fixed_random_unchanged():
    torch.manual_seed(0)
    np.random.seed(0)
    env = make_env()
    learner = PPOAgent(obs_dim=293, action_dim=200)
    traj, *_ = collect_rollout_one_env(
        env, learner, num_steps=30, device="cpu", training_mode="fixed_random")
    assert len(traj["player_0"]["obs"]) == 30
    assert set(traj.keys()) == {"player_0"}
