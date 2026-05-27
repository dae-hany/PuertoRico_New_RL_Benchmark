"""
agents/baselines.py — Baseline agents for the Puerto Rico RL benchmark.

Two baselines used in all experiments:
  - RandomAgent: stateless uniform-random policy over valid actions
  - PPOAgent: actor-critic with action masking, trained via self-play

Both agents expose the shared interface:
  get_action_and_value(obs_t, mask_t) -> (action, log_prob, entropy, value)

where obs_t is shape (B, 293) float32 and mask_t is shape (B, 200) float32.
"""

from agents.heuristic_bots import RandomBot as RandomAgent
from agents.ppo_agent import PPOAgent

__all__ = ["RandomAgent", "PPOAgent"]
