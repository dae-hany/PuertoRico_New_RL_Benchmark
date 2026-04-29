"""
CleanRL-style DQN Baseline for Puerto Rico RL Benchmark.
Demonstrates the challenges of Off-Policy learning in Puerto Rico due to Non-stationarity.
"""
import argparse
import os
import time

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper, PBRSWrapper
from benchmark.metrics_collector import BenchmarkMetricsCollector

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="dqn_baseline")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=50000)
    parser.add_argument("--use-pbrs", action="store_true", help="Use Potential-Based Reward Shaping")
    return parser.parse_args()

class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )

    def forward(self, x, mask):
        q_vals = self.network(x)
        # Mask invalid actions
        return q_vals + (mask - 1.0) * 1e8

if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.exp_name}_{args.seed}_{int(time.time())}"

    # Setup Environment
    base_env = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    if args.use_pbrs:
        base_env = PBRSWrapper(base_env)
        
    env = CleanRLAECWrapper(base_env)
    
    obs_dim = env.observation_space(env.possible_agents[0])["observation"].shape[0]
    action_dim = env.action_space(env.possible_agents[0]).n
    
    q_network = QNetwork(obs_dim, action_dim)
    optimizer = optim.Adam(q_network.parameters(), lr=1e-4)
    
    collector = BenchmarkMetricsCollector(run_name)
    
    # Training Loop Skeleton (DQN with Epsilon Greedy)
    env.reset(seed=args.seed)
    
    step = 0
    episode_length = 0
    epsilon = 0.1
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
        
        if np.random.rand() < epsilon:
            valid_actions = np.where(obs_dict["action_mask"] == 1)[0]
            action = int(np.random.choice(valid_actions)) if len(valid_actions) > 0 else 15
        else:
            with torch.no_grad():
                q_values = q_network(obs, mask)
                action = torch.argmax(q_values, dim=1).item()
            
        env.step(action)
        
        step += 1
        if step >= args.total_timesteps:
            break

    collector.save_report()
