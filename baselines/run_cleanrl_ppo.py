"""
CleanRL-style PPO Baseline for Puerto Rico RL Benchmark.
Demonstrates how to use the environment, wrapper, and benchmark metrics collector.
"""
import argparse
import os
import random
import time
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper, PBRSWrapper
from benchmark.metrics_collector import BenchmarkMetricsCollector

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="ppo_baseline")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=50000)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--use-pbrs", action="store_true", help="Use Potential-Based Reward Shaping")
    return parser.parse_args()

class Agent(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )
        self.actor = nn.Linear(256, action_dim)
        self.critic = nn.Linear(256, 1)

    def get_value(self, x):
        return self.critic(self.network(x))

    def get_action_and_value(self, x, mask, action=None):
        hidden = self.network(x)
        logits = self.actor(hidden)
        
        # Apply mask
        logits = logits + (mask - 1.0) * 1e8
        
        probs = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)

if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.exp_name}_{args.seed}_{int(time.time())}"

    # Setup Environment
    base_env = PuertoRicoEnv(num_players=3, random_seed_mode=False, fixed_seed=args.seed)
    
    if args.use_pbrs:
        base_env = PBRSWrapper(base_env)
        
    env = CleanRLAECWrapper(base_env)
    
    obs_dim = env.observation_space(env.possible_agents[0])["observation"].shape[0]
    action_dim = env.action_space(env.possible_agents[0]).n
    
    agent = Agent(obs_dim, action_dim)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    
    # Benchmark Collector
    collector = BenchmarkMetricsCollector(run_name)
    
    # Training Loop Skeleton
    env.reset(seed=args.seed)
    
    step = 0
    episode_length = 0
    for agent_name in env.agent_iter():
        obs_dict, reward, termination, truncation, info = env.last()
        episode_length += 1
        
        if termination or truncation:
            if all(env.terminations.values()) or all(env.truncations.values()):
                collector.add_episode_data(info, episode_length)
                episode_length = 0
            env.step(None)
            continue
            
        obs = torch.Tensor(obs_dict["observation"]).unsqueeze(0)
        mask = torch.Tensor(obs_dict["action_mask"]).unsqueeze(0)
        
        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(obs, mask)
            
        env.step(action.item())
        
        step += 1
        if step >= args.total_timesteps:
            break

    collector.save_report()
