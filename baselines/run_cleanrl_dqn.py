"""
CleanRL-style Double DQN Baseline for Puerto Rico RL Benchmark.
Demonstrates Experience Obsolescence in Off-Policy learning.
"""
import argparse
import os
import random
import time
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper, PBRSWrapper
from benchmark.metrics_collector import BenchmarkMetricsCollector

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="dqn_baseline")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=50000)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target-network-frequency", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--start-e", type=float, default=1.0)
    parser.add_argument("--end-e", type=float, default=0.05)
    parser.add_argument("--exploration-fraction", type=float, default=0.5)
    parser.add_argument("--learning-starts", type=int, default=10000)
    parser.add_argument("--train-frequency", type=int, default=4)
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
        return q_vals + (mask - 1.0) * 1e8

class ReplayBuffer:
    def __init__(self, capacity, obs_dim, device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        
        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32).to(device)
        self.masks = torch.zeros((capacity, 200), dtype=torch.float32).to(device)
        self.next_obs = torch.zeros((capacity, obs_dim), dtype=torch.float32).to(device)
        self.next_masks = torch.zeros((capacity, 200), dtype=torch.float32).to(device)
        self.actions = torch.zeros((capacity,), dtype=torch.int64).to(device)
        self.rewards = torch.zeros((capacity,), dtype=torch.float32).to(device)
        self.dones = torch.zeros((capacity,), dtype=torch.float32).to(device)

    def add(self, obs, mask, action, reward, next_obs, next_mask, done):
        self.obs[self.ptr] = obs
        self.masks[self.ptr] = mask
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.next_masks[self.ptr] = next_mask
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.masks[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_obs[idx],
            self.next_masks[idx],
            self.dones[idx]
        )

def linear_schedule(start_e, end_e, duration, t):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)

if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.exp_name}_{args.seed}_{int(time.time())}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    base_env = PuertoRicoEnv(num_players=3, random_seed_mode=False, fixed_seed=args.seed)
    if args.use_pbrs:
        base_env = PBRSWrapper(base_env)
        
    env = CleanRLAECWrapper(base_env)
    
    obs_dim = env.observation_space(env.possible_agents[0])["observation"].shape[0]
    action_dim = env.action_space(env.possible_agents[0]).n
    
    q_network = QNetwork(obs_dim, action_dim).to(device)
    target_network = QNetwork(obs_dim, action_dim).to(device)
    target_network.load_state_dict(q_network.state_dict())
    
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    rb = ReplayBuffer(args.buffer_size, obs_dim, device)
    
    collector = BenchmarkMetricsCollector(run_name)
    
    env.reset(seed=args.seed)
    
    global_step = 0
    episode_length = 0
    
    # Store previous state/action for each agent to form complete transitions
    # Dict format: agent -> (obs, mask, action)
    pending_transitions = {}
    
    print(f"Starting Double DQN training on {device}...")
    
    while global_step < args.total_timesteps:
        agent_name = env.agent_selection
        obs_dict, reward, termination, truncation, info = env.last()
        done = termination or truncation
        
        obs = torch.Tensor(obs_dict["observation"]).to(device)
        mask = torch.Tensor(obs_dict["action_mask"]).to(device)
        
        # If this agent has a pending transition, complete it and add to replay buffer
        if agent_name in pending_transitions:
            p_obs, p_mask, p_action = pending_transitions[agent_name]
            rb.add(p_obs, p_mask, p_action, reward, obs, mask, done)
            del pending_transitions[agent_name]
            
        if done:
            if all(env.terminations.values()) or all(env.truncations.values()):
                collector.add_episode_data(info, episode_length)
                episode_length = 0
                env.reset()
            else:
                env.step(None)
            continue
            
        episode_length += 1
        
        # Epsilon-greedy action selection
        epsilon = linear_schedule(args.start_e, args.end_e, args.exploration_fraction * args.total_timesteps, global_step)
        if random.random() < epsilon:
            valid_actions = np.where(obs_dict["action_mask"] == 1)[0]
            action = int(np.random.choice(valid_actions)) if len(valid_actions) > 0 else 15
        else:
            with torch.no_grad():
                q_values = q_network(obs.unsqueeze(0), mask.unsqueeze(0))
                action = torch.argmax(q_values, dim=1).item()
                
        # Save pending transition
        pending_transitions[agent_name] = (obs, mask, action)
        
        env.step(action)
        
        # Training logic
        if global_step > args.learning_starts and global_step % args.train_frequency == 0:
            b_obs, b_masks, b_actions, b_rewards, b_next_obs, b_next_masks, b_dones = rb.sample(args.batch_size)
            
            with torch.no_grad():
                # Double DQN logic
                next_online_q = q_network(b_next_obs, b_next_masks)
                next_actions = torch.argmax(next_online_q, dim=1)
                
                next_target_q = target_network(b_next_obs, b_next_masks)
                max_next_q = next_target_q.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                
                target_q = b_rewards + args.gamma * max_next_q * (1 - b_dones)
                
            current_q = q_network(b_obs, b_masks).gather(1, b_actions.unsqueeze(1)).squeeze(1)
            loss = F.mse_loss(current_q, target_q)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        if global_step % args.target_network_frequency == 0:
            target_network.load_state_dict(q_network.state_dict())
            
        global_step += 1

    collector.save_report()
    print("Training completed.")
