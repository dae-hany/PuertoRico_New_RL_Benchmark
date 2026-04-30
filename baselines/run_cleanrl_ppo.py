"""
CleanRL-style PPO Baseline for Puerto Rico RL Benchmark.
Demonstrates On-policy Stability Analysis in a multi-agent environment with Action Drafting.
"""
import argparse
import os
import random
import time
import sys
from collections import defaultdict

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper, PBRSWrapper
from benchmark.metrics_collector import BenchmarkMetricsCollector

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="ppo_baseline")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=50000)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--num-steps", type=int, default=1024, help="Steps per agent per update")
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--use-pbrs", action="store_true", help="Use Potential-Based Reward Shaping")
    return parser.parse_args()

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class Agent(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, 256)),
            nn.ReLU()
        )
        self.actor = layer_init(nn.Linear(256, action_dim), std=0.01)
        self.critic = layer_init(nn.Linear(256, 1), std=1)

    def get_value(self, x):
        return self.critic(self.network(x))

    def get_action_and_value(self, x, mask, action=None):
        hidden = self.network(x)
        logits = self.actor(hidden)
        
        # Apply mask
        logits = logits + (mask - 1.0) * 1e8
        
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)

class RolloutBuffer:
    def __init__(self, num_steps, obs_dim, device):
        self.obs = torch.zeros((num_steps, obs_dim)).to(device)
        self.masks = torch.zeros((num_steps, 200)).to(device)
        self.actions = torch.zeros((num_steps,)).to(device)
        self.logprobs = torch.zeros((num_steps,)).to(device)
        self.rewards = torch.zeros((num_steps,)).to(device)
        self.values = torch.zeros((num_steps,)).to(device)
        self.dones = torch.zeros((num_steps,)).to(device)
        self.ptr = 0
        self.num_steps = num_steps

    def insert_step(self, obs, mask, action, logprob, value):
        if self.ptr < self.num_steps:
            self.obs[self.ptr] = obs
            self.masks[self.ptr] = mask
            self.actions[self.ptr] = action
            self.logprobs[self.ptr] = logprob
            self.values[self.ptr] = value

    def insert_reward_done(self, reward, done):
        if self.ptr < self.num_steps:
            self.rewards[self.ptr] = reward
            self.dones[self.ptr] = done
            self.ptr += 1
            
    def is_full(self):
        return self.ptr >= self.num_steps

if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.exp_name}_{args.seed}_{int(time.time())}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Setup Environment
    base_env = PuertoRicoEnv(num_players=3, random_seed_mode=False, fixed_seed=args.seed)
    if args.use_pbrs:
        base_env = PBRSWrapper(base_env)
    env = CleanRLAECWrapper(base_env)
    
    obs_dim = env.observation_space(env.possible_agents[0])["observation"].shape[0]
    action_dim = env.action_space(env.possible_agents[0]).n
    
    agent = Agent(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    
    collector = BenchmarkMetricsCollector(run_name)
    
    # Per-agent buffers
    buffers = {a: RolloutBuffer(args.num_steps, obs_dim, device) for a in env.possible_agents}
    pending_transition = {a: False for a in env.possible_agents}
    
    global_step = 0
    env.reset(seed=args.seed)
    episode_length = 0
    
    print(f"Starting PPO training on {device}...")
    
    while global_step < args.total_timesteps:
        # Check if any buffer is full to trigger update
        if any(buffers[a].is_full() for a in env.possible_agents):
            b_obs_list, b_masks_list, b_actions_list, b_logprobs_list = [], [], [], []
            b_returns_list, b_advantages_list = [], []
            
            for a in env.possible_agents:
                buf = buffers[a]
                if buf.ptr == 0: continue
                
                with torch.no_grad():
                    advantages = torch.zeros(buf.ptr).to(device)
                    lastgaelam = 0
                    for t in reversed(range(buf.ptr)):
                        if t == buf.ptr - 1:
                            nextnonterminal = 1.0 - buf.dones[t]
                            nextvalues = 0.0 # Bootstrapping approximation for simplicity
                        else:
                            nextnonterminal = 1.0 - buf.dones[t]
                            nextvalues = buf.values[t + 1]
                        delta = buf.rewards[t] + args.gamma * nextvalues * nextnonterminal - buf.values[t]
                        advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                    returns = advantages + buf.values[:buf.ptr]
                
                b_obs_list.append(buf.obs[:buf.ptr])
                b_masks_list.append(buf.masks[:buf.ptr])
                b_actions_list.append(buf.actions[:buf.ptr])
                b_logprobs_list.append(buf.logprobs[:buf.ptr])
                b_returns_list.append(returns)
                b_advantages_list.append(advantages)
            
            b_obs = torch.cat(b_obs_list)
            b_masks = torch.cat(b_masks_list)
            b_actions = torch.cat(b_actions_list)
            b_logprobs = torch.cat(b_logprobs_list)
            b_returns = torch.cat(b_returns_list)
            b_advantages = torch.cat(b_advantages_list)
            
            # Optimize
            b_inds = np.arange(len(b_obs))
            for epoch in range(args.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, len(b_obs), args.minibatch_size):
                    end = start + args.minibatch_size
                    mb_inds = b_inds[start:end]
                    
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[mb_inds], b_masks[mb_inds], b_actions[mb_inds]
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()
                    
                    mb_advantages = b_advantages[mb_inds]
                    if len(mb_advantages) > 1:
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                    
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    
                    v_loss = 0.5 * ((newvalue.view(-1) - b_returns[mb_inds]) ** 2).mean()
                    ent_loss = entropy.mean()
                    
                    loss = pg_loss - args.ent_coef * ent_loss + v_loss * args.vf_coef
                    
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()

            # Reset buffers
            for a in env.possible_agents:
                buffers[a].ptr = 0
                pending_transition[a] = False

        # --- ROLLOUT PHASE ---
        agent_name = env.agent_selection
        obs_dict, reward, termination, truncation, info = env.last()
        done = termination or truncation
        
        # Assign reward and done to the pending transition of this agent
        if pending_transition[agent_name]:
            buffers[agent_name].insert_reward_done(reward, done)
            pending_transition[agent_name] = False
        
        if done:
            if all(env.terminations.values()) or all(env.truncations.values()):
                collector.add_episode_data(info, episode_length)
                episode_length = 0
                env.reset()
            else:
                env.step(None)
            continue
            
        episode_length += 1
        
        obs = torch.Tensor(obs_dict["observation"]).to(device)
        mask = torch.Tensor(obs_dict["action_mask"]).to(device)
        
        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(obs.unsqueeze(0), mask.unsqueeze(0))
            
        buffers[agent_name].insert_step(obs, mask, action.squeeze(), logprob.squeeze(), value.squeeze())
        pending_transition[agent_name] = True
        
        env.step(action.item())
        global_step += 1

    collector.save_report()
    print("Training completed.")
