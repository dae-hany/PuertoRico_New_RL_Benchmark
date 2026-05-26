"""
train_dqn.py — Double DQN Self-Play Training for Puerto Rico Benchmark

All 3 agents share a single DoubleDQNAgent network (parameter sharing self-play).
Transitions from all 3 agents are stored in a shared replay buffer.

Usage:
  python experiments/train_dqn.py
  python experiments/train_dqn.py --total_steps 3000000 --device cuda

Key hyperparameters (paper-level defaults):
  total_steps       : 3 000 000
  replay_buffer_size: 200 000
  batch_size        : 512
  lr                : 1e-4
  target_update_freq: 2 000
  eps_start         : 1.0  → eps_end : 0.05  over 1 000 000 steps
  learning_starts   : 10 000  (warm-up before updates begin)

Logging:
  - JSONL log every 10K steps → results/exp4_dqn/training_log.jsonl
  - Checkpoint every 500K steps → results/exp4_dqn/checkpoints/
"""

import argparse
import json
import os
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.dqn_agent import DoubleDQNAgent, ReplayBuffer
from configs.constants import Role

OBS_DIM   = 293
ACT_DIM   = 200
N_PLAYERS = 3


def make_env():
    env = PuertoRicoEnv(num_players=N_PLAYERS, random_seed_mode=True)
    return CleanRLAECWrapper(env)


def role_entropy(counts: dict) -> float:
    total = sum(counts.values()) or 1
    probs = [c / total for c in counts.values() if c > 0]
    return float(-sum(p * np.log(p + 1e-12) for p in probs))


def compute_epsilon(step: int, eps_start: float, eps_end: float,
                    eps_decay_steps: int) -> float:
    frac = min(1.0, step / eps_decay_steps)
    return eps_start + frac * (eps_end - eps_start)


def dqn_update(online: DoubleDQNAgent, target: DoubleDQNAgent,
               optimizer: optim.Optimizer, replay: ReplayBuffer,
               batch_size: int, gamma: float, device: str) -> float:
    """One gradient step of Double DQN."""
    (obs, next_obs, actions, rewards, dones,
     masks, next_masks) = replay.sample(batch_size, device)

    with torch.no_grad():
        # Double DQN: online selects action, target evaluates Q-value
        huge_neg   = torch.tensor(-1e8, device=device)
        next_q_online = online(next_obs)
        next_q_online = torch.where(next_masks > 0.5, next_q_online, huge_neg)
        next_actions  = next_q_online.argmax(dim=1)

        next_q_target = target(next_obs)
        next_q_values = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)

        target_q = rewards + gamma * next_q_values * (1.0 - dones)

    current_q = online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    loss = nn.functional.mse_loss(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), 10.0)
    optimizer.step()

    return float(loss.item())


def train(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    os.chdir(ROOT)
    out_dir  = args.out_dir
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "training_log.jsonl")

    # Networks
    online = DoubleDQNAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
    target = DoubleDQNAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()

    optimizer = optim.Adam(online.parameters(), lr=args.lr)
    replay    = ReplayBuffer(capacity=args.replay_buffer_size,
                             obs_dim=OBS_DIM, action_dim=ACT_DIM)

    global_step    = 0
    next_log_step  = args.log_interval
    next_ckpt_step = args.ckpt_interval

    recent_wins    = deque(maxlen=200)
    recent_vp      = deque(maxlen=200)
    recent_ep_lens = deque(maxlen=200)
    cumulative_roles = {r.name: 0 for r in Role}
    recent_losses  = deque(maxlen=1000)

    env       = make_env()
    env.reset()

    # Per-agent state tracking (for building transitions)
    prev_obs  = {}   # agent_name → np.ndarray
    prev_mask = {}

    t0 = time.time()
    ep_step_count = 0

    print(f"Training Double DQN | total_steps={args.total_steps:,} | "
          f"replay={args.replay_buffer_size:,} | lr={args.lr}")

    while global_step < args.total_steps:
        agent_name = env.agent_selection
        term  = env.terminations.get(agent_name, False)
        trunc = env.truncations.get(agent_name, False)

        # ── Dead step ─────────────────────────────────────────────────────
        if term or trunc:
            # Record episode end for player_0
            if agent_name == "player_0":
                base   = env.unwrapped
                scores = base.game.get_scores()
                best_vp = max(s[0] for s in scores)
                best_tb = max(s[1] for s in scores if s[0] == best_vp)
                winners = [i for i, s in enumerate(scores)
                           if s[0] == best_vp and s[1] == best_tb]
                recent_wins.append(1.0 if 0 in winners else 0.0)
                recent_vp.append(scores[0][0])
                recent_ep_lens.append(ep_step_count)
                for r, c in base.episode_metrics.get("role_selections", {}).items():
                    cumulative_roles[r] = cumulative_roles.get(r, 0) + c
                ep_step_count = 0

            env.step(None)
            if not env.agents:
                env.reset()
                prev_obs.clear()
                prev_mask.clear()
            continue

        # ── Observe ───────────────────────────────────────────────────────
        obs_dict = env.observe(agent_name)
        flat     = obs_dict["observation"].astype(np.float32)
        mask     = obs_dict["action_mask"].astype(np.float32)

        # ── Select action ─────────────────────────────────────────────────
        epsilon  = compute_epsilon(global_step, args.eps_start, args.eps_end,
                                   args.eps_decay_steps)
        obs_t    = torch.FloatTensor(flat).unsqueeze(0).to(device)
        mask_t   = torch.FloatTensor(mask).unsqueeze(0).to(device)
        action   = int(online.get_action(obs_t, mask_t, epsilon=epsilon).item())

        # ── Step ──────────────────────────────────────────────────────────
        env.step(action)
        global_step  += 1
        ep_step_count+= 1

        rew  = float(env.unwrapped.rewards.get(agent_name, 0.0))
        done = float(env.terminations.get(agent_name, False) or
                     env.truncations.get(agent_name, False))

        # ── Store transition ──────────────────────────────────────────────
        if agent_name in prev_obs:
            # Get next obs (current obs just computed above)
            replay.add(prev_obs[agent_name], flat, action, rew, done,
                       prev_mask[agent_name], mask)

        prev_obs[agent_name]  = flat
        prev_mask[agent_name] = mask

        if done:
            prev_obs.pop(agent_name, None)
            prev_mask.pop(agent_name, None)

        # ── Learning ─────────────────────────────────────────────────────
        if (len(replay) >= args.learning_starts and
                global_step % args.train_freq == 0):
            loss = dqn_update(online, target, optimizer, replay,
                              args.batch_size, args.gamma, device)
            recent_losses.append(loss)

        # ── Target network update ─────────────────────────────────────────
        if global_step % args.target_update_freq == 0:
            target.load_state_dict(online.state_dict())

        # ── Env reset ────────────────────────────────────────────────────
        if not env.agents:
            env.reset()
            prev_obs.clear()
            prev_mask.clear()
            ep_step_count = 0

        # ── Logging ──────────────────────────────────────────────────────
        if global_step >= next_log_step:
            wr   = float(np.mean(recent_wins))    if recent_wins    else 0.0
            mvp  = float(np.mean(recent_vp))      if recent_vp      else 0.0
            mlen = float(np.mean(recent_ep_lens)) if recent_ep_lens else 0.0
            ml   = float(np.mean(recent_losses))  if recent_losses  else 0.0
            rent = role_entropy(cumulative_roles)
            total_r = sum(cumulative_roles.values()) or 1
            rdist   = {r: c / total_r for r, c in cumulative_roles.items()}
            elapsed = time.time() - t0
            sps     = global_step / elapsed

            log_entry = {
                "step":          global_step,
                "win_rate":      round(wr,   4),
                "mean_vp":       round(mvp,  2),
                "mean_ep_len":   round(mlen, 1),
                "role_entropy":  round(rent, 4),
                "role_dist":     {r: round(v, 4) for r, v in rdist.items()},
                "dqn_loss":      round(ml,   4),
                "epsilon":       round(epsilon, 4),
                "replay_size":   len(replay),
                "episodes":      len(recent_wins),
                "sps":           round(sps, 1),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

            print(f"step={global_step:>8,} | wr={wr:.3f} | vp={mvp:.1f} | "
                  f"role_H={rent:.3f} | loss={ml:.4f} | eps={epsilon:.3f} | "
                  f"sps={sps:.0f}")
            next_log_step += args.log_interval

        # ── Checkpoint ───────────────────────────────────────────────────
        if global_step >= next_ckpt_step:
            ckpt_path = os.path.join(ckpt_dir, f"ckpt_{global_step:08d}.pt")
            torch.save({
                "step":        global_step,
                "model_state": online.state_dict(),
                "opt_state":   optimizer.state_dict(),
                "args":        vars(args),
            }, ckpt_path)
            print(f"  ✓ Checkpoint → {ckpt_path}")
            next_ckpt_step += args.ckpt_interval

    # Final checkpoint
    ckpt_path = os.path.join(ckpt_dir, "ckpt_final.pt")
    torch.save({"step": global_step, "model_state": online.state_dict(),
                "args": vars(args)}, ckpt_path)
    print(f"\n✓ Training done. Final checkpoint → {ckpt_path}")
    print(f"  Total time: {(time.time()-t0)/3600:.2f} h")


def parse_args():
    p = argparse.ArgumentParser(description="Double DQN Self-Play — Puerto Rico")
    p.add_argument("--total_steps",       type=int,   default=3_000_000)
    p.add_argument("--replay_buffer_size",type=int,   default=200_000)
    p.add_argument("--batch_size",        type=int,   default=512)
    p.add_argument("--lr",                type=float, default=1e-4)
    p.add_argument("--gamma",             type=float, default=0.99)
    p.add_argument("--eps_start",         type=float, default=1.0)
    p.add_argument("--eps_end",           type=float, default=0.05)
    p.add_argument("--eps_decay_steps",   type=int,   default=1_000_000)
    p.add_argument("--learning_starts",   type=int,   default=10_000)
    p.add_argument("--target_update_freq",type=int,   default=2_000)
    p.add_argument("--train_freq",        type=int,   default=4,
                   help="Update every N env steps")
    p.add_argument("--log_interval",      type=int,   default=10_000)
    p.add_argument("--ckpt_interval",     type=int,   default=500_000)
    p.add_argument("--out_dir",           type=str,   default="results/exp4_dqn")
    p.add_argument("--device",            type=str,   default="auto")
    p.add_argument("--seed",              type=int,   default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train(args)
