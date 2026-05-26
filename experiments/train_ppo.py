"""
train_ppo.py — PPO Self-Play Training for Puerto Rico Benchmark

All 3 agents share a single PPOAgent network (parameter sharing self-play).
Experiences from all 3 agents are pooled into the same rollout buffer and
used to update the shared network.

Usage:
  python experiments/train_ppo.py
  python experiments/train_ppo.py --total_steps 3000000 --device cuda

Key hyperparameters (paper-level defaults):
  total_steps : 3 000 000
  num_steps   : 512  (rollout length per update cycle)
  lr          : 2.5e-4  (linear decay to 0)
  clip_coef   : 0.2
  ent_coef    : 0.01
  n_epochs    : 4
  gamma       : 0.99
  gae_lambda  : 0.95

Logging:
  - JSONL log every 10K steps → results/exp3_ppo/training_log.jsonl
  - Checkpoint every 500K steps → results/exp3_ppo/checkpoints/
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
from agents.ppo_agent import PPOAgent
from configs.constants import Role

OBS_DIM   = 293
ACT_DIM   = 200
N_PLAYERS = 3


# ── environment factory ────────────────────────────────────────────────────────

def make_env():
    env = PuertoRicoEnv(num_players=N_PLAYERS, random_seed_mode=True)
    return CleanRLAECWrapper(env)


# ── rollout collection ─────────────────────────────────────────────────────────

def collect_rollout(env, agent, num_steps: int, device: str):
    """
    Collect `num_steps` AEC environment steps using the shared policy.
    Returns flat arrays for PPO update.
    """
    obs_buf      = np.zeros((num_steps, OBS_DIM), dtype=np.float32)
    act_buf      = np.zeros(num_steps,            dtype=np.int64)
    logp_buf     = np.zeros(num_steps,            dtype=np.float32)
    val_buf      = np.zeros(num_steps,            dtype=np.float32)
    rew_buf      = np.zeros(num_steps,            dtype=np.float32)
    done_buf     = np.zeros(num_steps,            dtype=np.float32)
    mask_buf     = np.zeros((num_steps, ACT_DIM), dtype=np.float32)

    # Episode-level statistics
    ep_returns_all  = []   # total VP of winner per episode (or mean VP)
    ep_wins_all     = []   # 1 if player_0 won
    ep_role_counts  = {r.name: 0 for r in Role}
    ep_lens         = []

    env.reset()
    step = 0
    ep_start = 0

    # Track per-agent rewards for episode detection
    last_ep_rewards = {f"player_{i}": 0.0 for i in range(N_PLAYERS)}
    ep_step_count = 0

    while step < num_steps:
        agent_name = env.agent_selection
        term = env.terminations.get(agent_name, False)
        trunc = env.truncations.get(agent_name, False)

        if term or trunc:
            # Accumulate episode stats when player_0's episode ends
            if agent_name == "player_0" and (term or trunc):
                base = env.unwrapped
                scores = base.game.get_scores()
                best_vp = max(s[0] for s in scores)
                best_tb = max(s[1] for s in scores if s[0] == best_vp)
                winners = [i for i, s in enumerate(scores)
                           if s[0] == best_vp and s[1] == best_tb]
                ep_wins_all.append(1.0 if 0 in winners else 0.0)
                ep_returns_all.append(scores[0][0])
                ep_lens.append(ep_step_count)
                for r, c in base.episode_metrics.get("role_selections", {}).items():
                    ep_role_counts[r] = ep_role_counts.get(r, 0) + c
                ep_step_count = 0

            env.step(None)
            # Check if env needs reset (all agents done)
            if not env.agents:
                env.reset()
            continue

        obs  = env.observe(agent_name)
        flat = obs["observation"].astype(np.float32)
        mask = obs["action_mask"].astype(np.float32)

        obs_t  = torch.FloatTensor(flat).unsqueeze(0).to(device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)

        with torch.no_grad():
            action, logp, _, value = agent.get_action_and_value(obs_t, mask_t)

        a   = int(action.item())
        env.step(a)
        ep_step_count += 1

        # Reward: get reward for the agent who just acted
        rew  = float(env.unwrapped.rewards.get(agent_name, 0.0))
        done = float(env.terminations.get(agent_name, False) or
                     env.truncations.get(agent_name, False))

        obs_buf[step]  = flat
        act_buf[step]  = a
        logp_buf[step] = float(logp.item())
        val_buf[step]  = float(value.item())
        rew_buf[step]  = rew
        done_buf[step] = done
        mask_buf[step] = mask
        step += 1

        if done and not env.agents:
            env.reset()
            ep_step_count = 0

    # Bootstrap value at end of rollout
    if env.agents:
        cur_agent = env.agent_selection
        term = env.terminations.get(cur_agent, False)
        trunc = env.truncations.get(cur_agent, False)
        if not term and not trunc:
            obs  = env.observe(cur_agent)
            flat = obs["observation"].astype(np.float32)
            mask = obs["action_mask"].astype(np.float32)
            obs_t  = torch.FloatTensor(flat).unsqueeze(0).to(device)
            mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)
            with torch.no_grad():
                bootstrap_val = float(agent.get_value(obs_t).item())
        else:
            bootstrap_val = 0.0
    else:
        bootstrap_val = 0.0

    return (obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf, mask_buf,
            bootstrap_val, ep_wins_all, ep_returns_all, ep_role_counts, ep_lens)


# ── GAE advantage computation ─────────────────────────────────────────────────

def compute_gae(rew_buf, val_buf, done_buf, bootstrap_val, gamma, gae_lambda):
    """Compute Generalized Advantage Estimation."""
    n = len(rew_buf)
    adv_buf  = np.zeros(n, dtype=np.float32)
    ret_buf  = np.zeros(n, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(n)):
        if t == n - 1:
            next_val = bootstrap_val
            next_done = 0.0
        else:
            next_val  = val_buf[t + 1]
            next_done = done_buf[t + 1]

        delta       = rew_buf[t] + gamma * next_val * (1 - next_done) - val_buf[t]
        last_gae    = delta + gamma * gae_lambda * (1 - next_done) * last_gae
        adv_buf[t]  = last_gae
        ret_buf[t]  = last_gae + val_buf[t]

    return adv_buf, ret_buf


# ── PPO update ────────────────────────────────────────────────────────────────

def ppo_update(agent, optimizer, obs_buf, act_buf, logp_buf, adv_buf, ret_buf,
               mask_buf, clip_coef, ent_coef, vf_coef, n_epochs, batch_size,
               device, max_grad_norm):
    """Run PPO update for n_epochs over the collected rollout."""
    n = len(obs_buf)
    obs_t   = torch.FloatTensor(obs_buf).to(device)
    act_t   = torch.LongTensor(act_buf).to(device)
    logp_old= torch.FloatTensor(logp_buf).to(device)
    adv_t   = torch.FloatTensor(adv_buf).to(device)
    ret_t   = torch.FloatTensor(ret_buf).to(device)
    mask_t  = torch.FloatTensor(mask_buf).to(device)

    # Normalize advantages
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    pg_losses, v_losses, ent_losses = [], [], []

    for _ in range(n_epochs):
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            _, new_logp, entropy, new_val = agent.get_action_and_value(
                obs_t[b], mask_t[b], action=act_t[b]
            )
            new_val = new_val.squeeze(-1)

            logratio = new_logp - logp_old[b]
            ratio    = logratio.exp()
            adv_b    = adv_t[b]

            pg1 = -adv_b * ratio
            pg2 = -adv_b * ratio.clamp(1 - clip_coef, 1 + clip_coef)
            pg_loss = torch.max(pg1, pg2).mean()

            v_loss  = 0.5 * (new_val - ret_t[b]).pow(2).mean()
            ent_loss= entropy.mean()
            loss    = pg_loss + vf_coef * v_loss - ent_coef * ent_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()

            pg_losses.append(pg_loss.item())
            v_losses.append(v_loss.item())
            ent_losses.append(ent_loss.item())

    return np.mean(pg_losses), np.mean(v_losses), np.mean(ent_losses)


# ── role selection entropy ─────────────────────────────────────────────────────

def role_entropy(counts: dict) -> float:
    total = sum(counts.values()) or 1
    probs = [c / total for c in counts.values() if c > 0]
    return float(-sum(p * np.log(p + 1e-12) for p in probs))


# ── main training loop ────────────────────────────────────────────────────────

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

    # Agent + optimizer
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    # LR scheduler: linear decay
    def lr_lambda(update):
        total_updates = args.total_steps // args.num_steps
        return max(0.0, 1.0 - update / total_updates)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    global_step    = 0
    update_count   = 0
    next_log_step  = args.log_interval
    next_ckpt_step = args.ckpt_interval

    # Rolling stats
    recent_wins    = deque(maxlen=200)
    recent_vp      = deque(maxlen=200)
    recent_ep_lens = deque(maxlen=200)
    cumulative_roles = {r.name: 0 for r in Role}

    env = make_env()
    t0  = time.time()

    print(f"Training PPO | total_steps={args.total_steps:,} | "
          f"num_steps={args.num_steps} | lr={args.lr}")

    while global_step < args.total_steps:
        agent.eval()
        (obs_b, act_b, logp_b, val_b, rew_b, done_b, mask_b,
         boot_v, ep_wins, ep_vps, ep_roles, ep_lens) = \
            collect_rollout(env, agent, args.num_steps, device)

        global_step += args.num_steps
        update_count += 1

        # Update rolling stats
        recent_wins.extend(ep_wins)
        recent_vp.extend(ep_vps)
        recent_ep_lens.extend(ep_lens)
        for r, c in ep_roles.items():
            cumulative_roles[r] = cumulative_roles.get(r, 0) + c

        adv_b, ret_b = compute_gae(rew_b, val_b, done_b, boot_v,
                                    args.gamma, args.gae_lambda)

        agent.train()
        pg_l, v_l, ent_l = ppo_update(
            agent, optimizer, obs_b, act_b, logp_b, adv_b, ret_b, mask_b,
            args.clip_coef, args.ent_coef, args.vf_coef, args.n_epochs,
            args.batch_size, device, args.max_grad_norm,
        )
        scheduler.step()

        # Logging
        if global_step >= next_log_step:
            wr   = float(np.mean(recent_wins))   if recent_wins   else 0.0
            mvp  = float(np.mean(recent_vp))     if recent_vp     else 0.0
            mlen = float(np.mean(recent_ep_lens))if recent_ep_lens else 0.0
            rent = role_entropy(cumulative_roles)

            total_r = sum(cumulative_roles.values()) or 1
            rdist   = {r: c/total_r for r, c in cumulative_roles.items()}

            elapsed = time.time() - t0
            sps     = global_step / elapsed

            log_entry = {
                "step":         global_step,
                "win_rate":     round(wr,   4),
                "mean_vp":      round(mvp,  2),
                "mean_ep_len":  round(mlen, 1),
                "role_entropy": round(rent, 4),
                "role_dist":    {r: round(v, 4) for r, v in rdist.items()},
                "pg_loss":      round(pg_l,  4),
                "v_loss":       round(v_l,   4),
                "ent_loss":     round(ent_l, 4),
                "lr":           round(optimizer.param_groups[0]["lr"], 6),
                "episodes":     len(recent_wins),
                "sps":          round(sps, 1),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

            print(f"step={global_step:>8,} | wr={wr:.3f} | "
                  f"vp={mvp:.1f} | role_H={rent:.3f} | "
                  f"pg={pg_l:.4f} v={v_l:.4f} | "
                  f"sps={sps:.0f}")
            next_log_step += args.log_interval

        # Checkpoint
        if global_step >= next_ckpt_step:
            ckpt_path = os.path.join(ckpt_dir, f"ckpt_{global_step:08d}.pt")
            torch.save({
                "step":        global_step,
                "model_state": agent.state_dict(),
                "opt_state":   optimizer.state_dict(),
                "args":        vars(args),
            }, ckpt_path)
            print(f"  ✓ Checkpoint → {ckpt_path}")
            next_ckpt_step += args.ckpt_interval

    # Final checkpoint
    ckpt_path = os.path.join(ckpt_dir, "ckpt_final.pt")
    torch.save({"step": global_step, "model_state": agent.state_dict(),
                "args": vars(args)}, ckpt_path)
    print(f"\n✓ Training done. Final checkpoint → {ckpt_path}")
    print(f"  Total time: {(time.time()-t0)/3600:.2f} h")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="PPO Self-Play Training — Puerto Rico")
    p.add_argument("--total_steps",  type=int,   default=3_000_000)
    p.add_argument("--num_steps",    type=int,   default=512,
                   help="Rollout length per update cycle (total AEC steps)")
    p.add_argument("--lr",           type=float, default=2.5e-4)
    p.add_argument("--clip_coef",    type=float, default=0.2)
    p.add_argument("--ent_coef",     type=float, default=0.01)
    p.add_argument("--vf_coef",      type=float, default=0.5)
    p.add_argument("--n_epochs",     type=int,   default=4)
    p.add_argument("--batch_size",   type=int,   default=512)
    p.add_argument("--gamma",        type=float, default=0.99)
    p.add_argument("--gae_lambda",   type=float, default=0.95)
    p.add_argument("--max_grad_norm",type=float, default=0.5)
    p.add_argument("--log_interval", type=int,   default=10_000)
    p.add_argument("--ckpt_interval",type=int,   default=500_000)
    p.add_argument("--out_dir",      type=str,   default="results/exp3_ppo")
    p.add_argument("--device",       type=str,   default="auto")
    p.add_argument("--seed",         type=int,   default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train(args)
