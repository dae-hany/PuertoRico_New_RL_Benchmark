import argparse
import os
import random
import time
import sys
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.distributions.categorical import Categorical

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper, PBRSWrapper

NUM_PLAYERS = 3
NUM_WORKERS = 38
TOTAL_TRAJECTORIES = NUM_WORKERS * NUM_PLAYERS
STEPS_PER_ENV = 512
BATCH_SIZE = TOTAL_TRAJECTORIES * STEPS_PER_ENV
MINIBATCH_SIZE = 4096
UPDATE_EPOCHS = 4

CMD_STEP = 0
CMD_SET_WEIGHTS = 1
CMD_CLOSE = 2

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="ppo_eval_exp")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=1500000)
    parser.add_argument("--eval-freq", type=int, default=100000)
    parser.add_argument("--eval-games-per-seat", type=int, default=50)
    parser.add_argument("--use-pbrs", action="store_true", help="Use Dense Reward (PBRS)")
    parser.add_argument("--out-csv", type=str, default="results.csv")
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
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

    def get_action_and_value(self, x, mask, action=None):
        hidden = self.network(x)
        logits = self.actor(hidden)
        logits = logits + (mask - 1.0) * 1e8
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)

def rollout_worker(worker_id, buffer_indices, conn, shared_bufs, obs_dim, action_dim, use_pbrs):
    base_env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
    if use_pbrs:
        base_env = PBRSWrapper(base_env)
    env = CleanRLAECWrapper(base_env)
    
    local_agent = Agent(obs_dim, action_dim)
    local_agent.eval()

    s_obs, s_mask, s_act, s_logp, s_rew, s_done, s_val, s_next_val = shared_bufs

    env_initialized = False
    agent_generator = None
    agent_name = None
    episode_length = 0
    
    while True:
        cmd, data = conn.recv()

        if cmd == CMD_SET_WEIGHTS:
            local_agent.load_state_dict(data)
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

            step_idx_array = {b_id: 0 for b_id in buffer_indices}
            traj_mapping = {i: buffer_indices[i] for i in range(NUM_PLAYERS)}
            finished_buffers = 0
            
            while True:
                if agent_name is None:
                    try:
                        agent_name = next(agent_generator)
                    except StopIteration:
                        env.reset()
                        agent_generator = iter(env.agent_iter())
                        agent_name = next(agent_generator)
                        episode_length = 0

                obs, reward, termination, truncation, info = env.last()
                p_idx = int(agent_name.split("_")[1])
                b_idx = traj_mapping[p_idx]
                s_idx = step_idx_array[b_idx]

                if termination or truncation:
                    if s_idx <= STEPS_PER_ENV:
                        if s_idx > 0:
                            s_rew[b_idx, s_idx - 1] = reward
                            s_done[b_idx, s_idx - 1] = 1.0
                        if s_idx == STEPS_PER_ENV:
                            s_next_val[b_idx] = 0.0
                            finished_buffers += 1
                            step_idx_array[b_idx] = STEPS_PER_ENV + 1
                            if finished_buffers == len(buffer_indices):
                                conn.send({"status": "done"})
                                break
                    env.step(None)
                    episode_length += 1
                    agent_name = None
                    continue

                if s_idx <= STEPS_PER_ENV:
                    if s_idx > 0:
                        s_rew[b_idx, s_idx - 1] = reward
                        s_done[b_idx, s_idx - 1] = 0.0

                flat_obs = obs["observation"]
                mask = obs["action_mask"]
                obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
                mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)

                if s_idx == STEPS_PER_ENV:
                    with torch.no_grad():
                        _, _, _, val = local_agent.get_action_and_value(obs_t, mask_t)
                    s_next_val[b_idx] = val.item()
                    finished_buffers += 1
                    step_idx_array[b_idx] = STEPS_PER_ENV + 1
                    if finished_buffers == len(buffer_indices):
                        conn.send({"status": "done"})
                        break
                        
                    with torch.no_grad():
                        action, _, _, _ = local_agent.get_action_and_value(obs_t, mask_t)
                    env.step(action.item())
                    episode_length += 1
                    agent_name = None
                    continue

                elif s_idx > STEPS_PER_ENV:
                    with torch.no_grad():
                        action, _, _, _ = local_agent.get_action_and_value(obs_t, mask_t)
                    env.step(action.item())
                    episode_length += 1
                    agent_name = None
                    continue

                with torch.no_grad():
                    action, logp, _, val = local_agent.get_action_and_value(obs_t, mask_t)

                s_obs[b_idx, s_idx] = torch.from_numpy(flat_obs)
                s_mask[b_idx, s_idx] = torch.from_numpy(mask)
                s_act[b_idx, s_idx] = action.item()
                s_logp[b_idx, s_idx] = logp.item()
                s_val[b_idx, s_idx] = val.item()

                env.step(action.item())
                episode_length += 1
                agent_name = None
                step_idx_array[b_idx] += 1

def evaluate_policy(agent, obs_dim, action_dim, device, n_games_per_seat=50):
    wins = 0
    total_games = 0
    agent.eval()
    
    for seat in range(NUM_PLAYERS):
        for _ in range(n_games_per_seat):
            base_env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
            env = CleanRLAECWrapper(base_env)
            env.reset()
            
            episode_metrics = None
            for agent_name in env.agent_iter():
                obs, reward, termination, truncation, info = env.last()
                if termination or truncation:
                    if episode_metrics is None and "episode_metrics" in info:
                        episode_metrics = info["episode_metrics"]
                    env.step(None)
                    continue
                
                p_idx = int(agent_name.split("_")[1])
                flat_obs = obs["observation"]
                mask = obs["action_mask"]
                
                if p_idx == seat:
                    obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0).to(device)
                    mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = agent.actor(agent.network(obs_t)) + (mask_t - 1.0) * 1e8
                        action = torch.argmax(logits, dim=1).item()
                else:
                    valid = np.where(mask == 1)[0]
                    action = int(random.choice(valid)) if len(valid) > 0 else 15
                
                env.step(action)
                
            if episode_metrics and "player_stats" in episode_metrics:
                player_stats = episode_metrics["player_stats"]
                trained_name = f"player_{seat}"
                trained_vp = player_stats.get(trained_name, {}).get("total_vp", 0)
                others_max_vp = max(
                    s.get("total_vp", 0) for k, s in player_stats.items() if k != trained_name
                )
                if trained_vp > others_max_vp:
                    wins += 1
            total_games += 1
            
    agent.train()
    return wins / max(1, total_games)

def train():
    args = parse_args()
    
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    temp_base_env = PuertoRicoEnv(num_players=NUM_PLAYERS)
    temp_env = CleanRLAECWrapper(temp_base_env)
    obs_dim = temp_env.observation_space(temp_env.possible_agents[0])["observation"].shape[0]
    action_dim = temp_env.action_space(temp_env.possible_agents[0]).n
    del temp_env
    del temp_base_env

    shared_bufs = (
        torch.zeros((TOTAL_TRAJECTORIES, STEPS_PER_ENV, obs_dim)).share_memory_(),
        torch.zeros((TOTAL_TRAJECTORIES, STEPS_PER_ENV, action_dim)).share_memory_(),
        torch.zeros((TOTAL_TRAJECTORIES, STEPS_PER_ENV)).share_memory_(),
        torch.zeros((TOTAL_TRAJECTORIES, STEPS_PER_ENV)).share_memory_(),
        torch.zeros((TOTAL_TRAJECTORIES, STEPS_PER_ENV)).share_memory_(),
        torch.zeros((TOTAL_TRAJECTORIES, STEPS_PER_ENV)).share_memory_(),
        torch.zeros((TOTAL_TRAJECTORIES, STEPS_PER_ENV)).share_memory_(),
        torch.zeros(TOTAL_TRAJECTORIES).share_memory_(),
    )

    agent = Agent(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    processes, conns = [], []
    for i in range(NUM_WORKERS):
        parent_conn, child_conn = mp.Pipe()
        b_idx_list = [i * 3, i * 3 + 1, i * 3 + 2]
        p = mp.Process(target=rollout_worker, args=(i, b_idx_list, child_conn, shared_bufs, obs_dim, action_dim, args.use_pbrs))
        p.start()
        processes.append(p)
        conns.append(parent_conn)

    global_step = 0
    total_updates = args.total_timesteps // BATCH_SIZE
    
    csv_results = []
    
    print(f"Starting Training: use_pbrs={args.use_pbrs}")
    
    # Evaluate at step 0
    print(f"Evaluating initial policy (step 0)...")
    win_rate = evaluate_policy(agent, obs_dim, action_dim, device, args.eval_games_per_seat)
    print(f"Step: 0 | Eval Win Rate: {win_rate:.3f}")
    csv_results.append({"timestep": 0, "win_rate": win_rate})
    pd.DataFrame(csv_results).to_csv(args.out_csv, index=False)
    
    next_eval_step = args.eval_freq

    try:
        for update in range(1, total_updates + 1):
            frac = 1.0 - (update - 1.0) / total_updates
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

            shared_weights = {k: v.cpu() for k, v in agent.state_dict().items()}
            for conn in conns:
                conn.send((CMD_SET_WEIGHTS, shared_weights))
                conn.send((CMD_STEP, None))

            results = [conn.recv() for conn in conns]

            obs_b, mask_b, act_b, logp_b, rew_b, done_b, val_b, next_val_arr = [b.clone() for b in shared_bufs]

            advantages = torch.zeros_like(rew_b)
            lastgaelam = 0
            for t in reversed(range(STEPS_PER_ENV)):
                nextnonterminal = 1.0 - done_b[:, t]
                nextvalues = next_val_arr if t == STEPS_PER_ENV - 1 else val_b[:, t + 1]
                delta = rew_b[:, t] + args.gamma * nextvalues * nextnonterminal - val_b[:, t]
                advantages[:, t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns_b = advantages + val_b

            obs_t = obs_b.reshape(-1, obs_dim).to(device)
            mask_t = mask_b.reshape(-1, action_dim).to(device)
            act_t = act_b.reshape(-1).to(device)
            logp_t = logp_b.reshape(-1).to(device)
            adv_t = advantages.reshape(-1).to(device)
            ret_t = returns_b.reshape(-1).to(device)

            b_inds = np.arange(BATCH_SIZE)

            for epoch in range(UPDATE_EPOCHS):
                np.random.shuffle(b_inds)
                for start in range(0, BATCH_SIZE, MINIBATCH_SIZE):
                    end = start + MINIBATCH_SIZE
                    mb = b_inds[start:end]

                    _, newlogp, entropy, newval = agent.get_action_and_value(obs_t[mb], mask_t[mb], act_t[mb])
                    ratio = (newlogp - logp_t[mb]).exp()
                    mb_adv = (adv_t[mb] - adv_t[mb].mean()) / (adv_t[mb].std() + 1e-8)

                    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    v_loss = 0.5 * ((newval.view(-1) - ret_t[mb]) ** 2).mean()
                    loss = pg_loss - args.ent_coef * entropy.mean() + v_loss * args.vf_coef

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()

            global_step += BATCH_SIZE

            if global_step >= next_eval_step or update == total_updates:
                print(f"Evaluating policy at step {global_step}...")
                win_rate = evaluate_policy(agent, obs_dim, action_dim, device, args.eval_games_per_seat)
                print(f"Step: {global_step} | Eval Win Rate: {win_rate:.3f}")
                
                csv_results.append({"timestep": global_step, "win_rate": win_rate})
                pd.DataFrame(csv_results).to_csv(args.out_csv, index=False)
                
                next_eval_step += args.eval_freq

    finally:
        for conn in conns:
            conn.send((CMD_CLOSE, None))
        for p in processes:
            p.join()
            
    print(f"Training completed. Results saved to {args.out_csv}")

if __name__ == "__main__":
    train()
