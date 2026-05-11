"""
CleanRL-style Double DQN Baseline for Puerto Rico RL Benchmark.
Refactored to use highly efficient torch.multiprocessing.
Utilizes 38 CPU cores for massive asynchronous data collection.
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
import torch.multiprocessing as mp

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from benchmark.metrics_collector import BenchmarkMetricsCollector

NUM_PLAYERS = 3
NUM_WORKERS = 38
STEPS_PER_WORKER = 128  # Transitions collected per worker per iteration
BATCH_ADDED_PER_ITER = NUM_WORKERS * STEPS_PER_WORKER

# Pipe command constants
CMD_STEP = 0
CMD_SET_WEIGHTS = 1
CMD_CLOSE = 2

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="dqn_mp_baseline")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=3000000)  # ~617 iterations; more time for Q-value propagation under sparse rewards
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--buffer-size", type=int, default=200000)  # larger buffer to retain sparse terminal rewards longer
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target-network-frequency", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--start-e", type=float, default=1.0)
    parser.add_argument("--end-e", type=float, default=0.05)
    parser.add_argument("--exploration-fraction", type=float, default=0.5)
    parser.add_argument("--learning-starts", type=int, default=10000)
    parser.add_argument("--train-frequency", type=int, default=16)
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

    def add_batch(self, obs, mask, action, reward, next_obs, next_mask, done):
        batch_size = obs.shape[0]
        if self.ptr + batch_size <= self.capacity:
            self.obs[self.ptr:self.ptr+batch_size] = obs
            self.masks[self.ptr:self.ptr+batch_size] = mask
            self.actions[self.ptr:self.ptr+batch_size] = action
            self.rewards[self.ptr:self.ptr+batch_size] = reward
            self.next_obs[self.ptr:self.ptr+batch_size] = next_obs
            self.next_masks[self.ptr:self.ptr+batch_size] = next_mask
            self.dones[self.ptr:self.ptr+batch_size] = done
            self.ptr = (self.ptr + batch_size) % self.capacity
            self.size = min(self.size + batch_size, self.capacity)
        else:
            # Handle wrap-around
            overflow = (self.ptr + batch_size) - self.capacity
            remain = batch_size - overflow
            self.obs[self.ptr:] = obs[:remain]
            self.masks[self.ptr:] = mask[:remain]
            self.actions[self.ptr:] = action[:remain]
            self.rewards[self.ptr:] = reward[:remain]
            self.next_obs[self.ptr:] = next_obs[:remain]
            self.next_masks[self.ptr:] = next_mask[:remain]
            self.dones[self.ptr:] = done[:remain]
            
            self.obs[:overflow] = obs[remain:]
            self.masks[:overflow] = mask[remain:]
            self.actions[:overflow] = action[remain:]
            self.rewards[:overflow] = reward[remain:]
            self.next_obs[:overflow] = next_obs[remain:]
            self.next_masks[:overflow] = next_mask[remain:]
            self.dones[:overflow] = done[remain:]
            
            self.ptr = overflow
            self.size = self.capacity

    def sample(self, batch_size):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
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

def rollout_worker(worker_id, conn, obs_dim, action_dim):
    base_env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
    env = CleanRLAECWrapper(base_env)
    q_network = QNetwork(obs_dim, action_dim)
    q_network.eval()
    
    epsilon = 1.0

    # Local buffers
    l_obs = np.zeros((STEPS_PER_WORKER, obs_dim), dtype=np.float32)
    l_mask = np.zeros((STEPS_PER_WORKER, 200), dtype=np.float32)
    l_act = np.zeros((STEPS_PER_WORKER,), dtype=np.int64)
    l_rew = np.zeros((STEPS_PER_WORKER,), dtype=np.float32)
    l_next_obs = np.zeros((STEPS_PER_WORKER, obs_dim), dtype=np.float32)
    l_next_mask = np.zeros((STEPS_PER_WORKER, 200), dtype=np.float32)
    l_done = np.zeros((STEPS_PER_WORKER,), dtype=np.float32)
    
    env_initialized = False
    agent_generator = None
    agent_name = None
    pending_transitions = {}
    episode_length = 0
    
    while True:
        cmd, data = conn.recv()
        
        if cmd == CMD_SET_WEIGHTS:
            state_dict, eps = data
            q_network.load_state_dict(state_dict)
            epsilon = eps
            continue
        elif cmd == CMD_CLOSE:
            break
        elif cmd == CMD_STEP:
            if not env_initialized:
                env.reset()
                agent_generator = iter(env.agent_iter())
                agent_name = None
                env_initialized = True
                episode_length = 0
                
            step_count = 0
            collected_stats = []

            while step_count < STEPS_PER_WORKER:
                if agent_name is None:
                    try:
                        agent_name = next(agent_generator)
                    except StopIteration:
                        # Terminal state for pending transitions
                        for a in pending_transitions:
                            if pending_transitions[a] is not None:
                                p_obs, p_mask, p_act = pending_transitions[a]
                                l_obs[step_count] = p_obs
                                l_mask[step_count] = p_mask
                                l_act[step_count] = p_act
                                l_rew[step_count] = env.rewards[a]
                                l_next_obs[step_count] = np.zeros(obs_dim)
                                l_next_mask[step_count] = np.zeros(200)
                                l_done[step_count] = 1.0
                                step_count += 1
                                pending_transitions[a] = None
                                if step_count >= STEPS_PER_WORKER:
                                    break
                                    
                        env.reset()
                        agent_generator = iter(env.agent_iter())
                        agent_name = next(agent_generator)
                        episode_length = 0
                        if step_count >= STEPS_PER_WORKER:
                            break

                obs, reward, termination, truncation, info = env.last()
                done = termination or truncation
                
                if done:
                    p_idx = int(agent_name.split("_")[1])
                    if "episode_metrics" in info and p_idx == 0:
                        collected_stats.append((info["episode_metrics"], episode_length))
                
                # Resolve pending transition for this agent
                if agent_name in pending_transitions and pending_transitions[agent_name] is not None:
                    p_obs, p_mask, p_act = pending_transitions[agent_name]
                    l_obs[step_count] = p_obs
                    l_mask[step_count] = p_mask
                    l_act[step_count] = p_act
                    l_rew[step_count] = reward
                    l_next_obs[step_count] = obs["observation"]
                    l_next_mask[step_count] = obs["action_mask"]
                    l_done[step_count] = float(done)
                    step_count += 1
                    pending_transitions[agent_name] = None
                    
                if step_count >= STEPS_PER_WORKER:
                    # Current turn must be deferred
                    break

                if done:
                    env.step(None)
                    episode_length += 1
                    agent_name = None
                    continue

                flat_obs = obs["observation"]
                mask = obs["action_mask"]
                
                # Epsilon-greedy
                if random.random() < epsilon:
                    valid_actions = np.where(mask == 1)[0]
                    action = random.choice(valid_actions) if len(valid_actions) > 0 else 15
                else:
                    obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
                    mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        q_vals = q_network(obs_t, mask_t)
                        action = torch.argmax(q_vals, dim=1).item()

                pending_transitions[agent_name] = (flat_obs, mask, action)
                env.step(action)
                episode_length += 1
                agent_name = None
                
            # Send collected batch back
            conn.send({
                "batch": (l_obs, l_mask, l_act, l_rew, l_next_obs, l_next_mask, l_done),
                "stats": collected_stats
            })

def train():
    args = parse_args()
    
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"{args.exp_name}_{args.seed}_{int(time.time())}"
    collector = BenchmarkMetricsCollector(run_name)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    temp_base_env = PuertoRicoEnv(num_players=NUM_PLAYERS)
    temp_env = CleanRLAECWrapper(temp_base_env)
    obs_dim = temp_env.observation_space(temp_env.possible_agents[0])["observation"].shape[0]
    action_dim = temp_env.action_space(temp_env.possible_agents[0]).n
    del temp_env
    del temp_base_env

    q_network = QNetwork(obs_dim, action_dim).to(device)
    target_network = QNetwork(obs_dim, action_dim).to(device)
    target_network.load_state_dict(q_network.state_dict())
    
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    rb = ReplayBuffer(args.buffer_size, obs_dim, device)

    processes, conns = [], []
    for i in range(NUM_WORKERS):
        parent_conn, child_conn = mp.Pipe()
        p = mp.Process(target=rollout_worker, args=(i, child_conn, obs_dim, action_dim))
        p.start()
        processes.append(p)
        conns.append(parent_conn)

    global_step = 0
    train_start = time.time()
    
    # Pre-calculate schedule duration
    schedule_duration = args.total_timesteps * args.exploration_fraction

    print(f"Starting Multi-processed DQN on {device} with {NUM_WORKERS} workers...")

    try:
        while global_step < args.total_timesteps:
            epsilon = linear_schedule(args.start_e, args.end_e, schedule_duration, global_step)
            
            # Broadcast weights and epsilon
            shared_weights = {k: v.cpu() for k, v in q_network.state_dict().items()}
            for conn in conns:
                conn.send((CMD_SET_WEIGHTS, (shared_weights, epsilon)))
                conn.send((CMD_STEP, None))

            # Receive transitions
            results = [conn.recv() for conn in conns]
            
            for res in results:
                b_obs, b_mask, b_act, b_rew, b_nobs, b_nmask, b_done = res["batch"]
                rb.add_batch(
                    torch.from_numpy(b_obs).to(device),
                    torch.from_numpy(b_mask).to(device),
                    torch.from_numpy(b_act).to(device),
                    torch.from_numpy(b_rew).to(device),
                    torch.from_numpy(b_nobs).to(device),
                    torch.from_numpy(b_nmask).to(device),
                    torch.from_numpy(b_done).to(device)
                )
                for stats, ep_len in res["stats"]:
                    if stats:
                        collector.add_episode_data({"episode_metrics": stats}, ep_len)
                        
            global_step += BATCH_ADDED_PER_ITER
            
            # Training Phase
            if global_step > args.learning_starts:
                num_updates = BATCH_ADDED_PER_ITER // args.train_frequency
                losses = []
                for _ in range(num_updates):
                    obs_b, masks_b, actions_b, rewards_b, next_obs_b, next_masks_b, dones_b = rb.sample(args.batch_size)
                    
                    with torch.no_grad():
                        target_max, _ = target_network(next_obs_b, next_masks_b).max(dim=1)
                        td_target = rewards_b + args.gamma * target_max * (1 - dones_b)
                        
                    old_val = q_network(obs_b, masks_b).gather(1, actions_b.unsqueeze(1)).squeeze(1)
                    loss = nn.functional.mse_loss(td_target, old_val)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
                    
                # Update target network
                if (global_step // args.target_network_frequency) > ((global_step - BATCH_ADDED_PER_ITER) // args.target_network_frequency):
                    target_network.load_state_dict(q_network.state_dict())
                    
                elapsed = time.time() - train_start
                fps = global_step / elapsed
                print(f"Step: {global_step}/{args.total_timesteps} | FPS: {int(fps)} | Eps: {epsilon:.3f} | Loss: {np.mean(losses):.4f}")

    finally:
        collector.save_report()

        # Save trained agent
        save_dir = os.path.join(collector.output_dir, run_name)
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, "agent.pt")
        torch.save({
            "model_state_dict": q_network.state_dict(),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "args": vars(args),
            "global_step": global_step,
        }, model_path)
        print(f"DQN agent saved to {model_path}")

        for conn in conns:
            conn.send((CMD_CLOSE, None))
        for p in processes:
            p.join()

if __name__ == "__main__":
    train()
