"""
evaluate.py — Standalone evaluation for Puerto Rico trained agents.

Usage:
  python evaluate.py \\
      --checkpoint results/ppo_v2/checkpoints/ckpt_final.pt \\
      --agents ppo random random \\
      --n_games 1000

Agent tokens:
  ppo    — PPOAgent loaded from --checkpoint
  random — RandomBot (stateless uniform-random)
  ava    — ActionValueAgent (one-step lookahead heuristic)

Outputs:
  - Formatted table to stdout
  - JSON result file to results/eval_<timestamp>.json
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.ppo_agent import PPOAgent
from agents.heuristic_bots import RandomBot
from agents.action_value_agent import ActionValueAgent

OBS_DIM = 293
ACT_DIM = 200


# ── Wilson score 95% confidence interval for a proportion ────────────────────

def wilson_ci(wins: int, n: int, z: float = 1.96):
    """Returns (lower, upper) Wilson score CI for win_rate = wins/n."""
    if n == 0:
        return 0.0, 0.0
    p    = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


# ── environment factory ───────────────────────────────────────────────────────

def make_env(seed=None):
    env = PuertoRicoEnv(num_players=3, random_seed_mode=(seed is not None),
                        fixed_seed=seed if seed is not None else 42)
    return CleanRLAECWrapper(env)


# ── agent builder ─────────────────────────────────────────────────────────────

def build_agents(tokens: list[str], checkpoint: str, device: str) -> list:
    agents = []
    ppo_loaded = None

    for tok in tokens:
        tok = tok.lower()
        if tok == "ppo":
            if ppo_loaded is None:
                if not checkpoint:
                    raise ValueError("--checkpoint is required when using 'ppo' agent token")
                if not os.path.exists(checkpoint):
                    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
                ckpt = torch.load(checkpoint, map_location=device)
                ppo_agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
                ppo_agent.load_state_dict(ckpt["model_state"])
                ppo_agent.eval()
                ppo_loaded = ppo_agent
                print(f"Loaded PPO checkpoint: {checkpoint}  "
                      f"(step={ckpt.get('step', '?')})")
            agents.append(ppo_loaded)
        elif tok == "random":
            agents.append(RandomBot())
        elif tok == "ava":
            agents.append(ActionValueAgent())
        else:
            raise ValueError(f"Unknown agent token '{tok}'. Use: ppo, random, ava")

    if len(agents) != 3:
        raise ValueError(f"Need exactly 3 agents for a 3-player game, got {len(agents)}")
    return agents


# ── single episode ────────────────────────────────────────────────────────────

def run_episode(agents: list, seed: int | None, device: str) -> dict:
    env = make_env(seed)
    env.reset()
    ep_steps = 0

    while env.agents:
        agent_name = env.agent_selection
        term  = env.terminations.get(agent_name, False)
        trunc = env.truncations.get(agent_name, False)
        if term or trunc:
            env.step(None)
            continue

        obs  = env.observe(agent_name)
        flat = obs["observation"].astype(np.float32)
        mask = obs["action_mask"].astype(np.float32)
        obs_t  = torch.FloatTensor(flat).unsqueeze(0).to(device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)

        p_idx  = env.unwrapped.agent_name_mapping[agent_name]
        agent  = agents[p_idx]

        if hasattr(agent, "set_env"):
            agent.set_env(env.unwrapped)

        with torch.no_grad():
            action_t, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
        env.step(int(action_t.item()))
        ep_steps += 1

    base    = env.unwrapped
    scores  = base.game.get_scores()
    best_vp = max(s[0] for s in scores)
    best_tb = max(s[1] for s in scores if s[0] == best_vp)
    winners = [i for i, s in enumerate(scores)
               if s[0] == best_vp and s[1] == best_tb]

    return {
        "winner":    winners[0] if len(winners) == 1 else -1,
        "winners":   winners,
        "total_vp":  [s[0] for s in scores],
        "ep_steps":  ep_steps,
    }


# ── main evaluation ───────────────────────────────────────────────────────────

def evaluate(agents: list, n_games: int, tokens: list[str],
             device: str, seed_offset: int) -> dict:
    wins   = [0] * 3
    vps    = [[] for _ in range(3)]
    ep_lens = []

    t0 = time.time()
    for g in range(n_games):
        seed  = g + seed_offset
        stats = run_episode(agents, seed, device)
        for w in stats["winners"]:
            wins[w] += 1.0 / len(stats["winners"])
        for i, vp in enumerate(stats["total_vp"]):
            vps[i].append(vp)
        ep_lens.append(stats["ep_steps"])

        if (g + 1) % max(1, n_games // 10) == 0:
            elapsed = time.time() - t0
            print(f"  {g+1}/{n_games} games | elapsed {elapsed:.0f}s")

    elapsed = time.time() - t0
    win_rates = [w / n_games for w in wins]
    ci        = [wilson_ci(int(round(w)), n_games) for w in wins]

    result = {
        "n_games":     n_games,
        "tokens":      tokens,
        "win_rates":   win_rates,
        "win_ci_95":   ci,
        "mean_vp":     [float(np.mean(v)) for v in vps],
        "std_vp":      [float(np.std(v))  for v in vps],
        "mean_ep_len": float(np.mean(ep_lens)),
        "std_ep_len":  float(np.std(ep_lens)),
        "elapsed_s":   round(elapsed, 1),
    }
    return result


def print_results(result: dict):
    tokens    = result["tokens"]
    win_rates = result["win_rates"]
    ci        = result["win_ci_95"]
    mean_vp   = result["mean_vp"]
    std_vp    = result["std_vp"]

    print(f"\n{'='*60}")
    print(f"  Evaluation: {result['n_games']} games")
    print(f"{'='*60}")
    print(f"\n  Win rates (95% CI, Wilson):")
    for i, tok in enumerate(tokens):
        lo, hi = ci[i]
        margin = (hi - lo) / 2
        print(f"    player_{i} [{tok:<6}] : {win_rates[i]:.3f} ± {margin:.3f}"
              f"  [{lo:.3f}, {hi:.3f}]")

    print(f"\n  Mean VP ± std:")
    for i, tok in enumerate(tokens):
        print(f"    player_{i} [{tok:<6}] : {mean_vp[i]:.1f} ± {std_vp[i]:.1f}")

    print(f"\n  Mean game length : {result['mean_ep_len']:.1f} ± {result['std_ep_len']:.1f} steps")
    print(f"  Elapsed          : {result['elapsed_s']:.1f}s")

    total_wr = sum(win_rates)
    status   = "✓" if abs(total_wr - 1.0) < 0.01 else "✗  MISMATCH"
    print(f"\n  Sum of win rates : {total_wr:.3f}  {status}")
    print(f"{'='*60}\n")

    nan_check = (
        any(math.isnan(w) for w in win_rates) or
        any(math.isnan(v) for v in mean_vp)
    )
    if nan_check:
        print("  WARNING: NaN values detected in results!")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Puerto Rico Agent Evaluation")
    p.add_argument("--checkpoint", type=str, default="",
                   help="Path to PPO checkpoint (.pt), required if 'ppo' is in --agents")
    p.add_argument("--agents", nargs=3, default=["ppo", "random", "random"],
                   metavar="AGENT",
                   help="3 agent tokens: ppo | random | ava (e.g. ppo random random)")
    p.add_argument("--n_games",    type=int, default=1000)
    p.add_argument("--device",     type=str, default="auto")
    p.add_argument("--seed",       type=int, default=0,
                   help="Seed offset for episode RNG")
    p.add_argument("--out_dir",    type=str, default="results",
                   help="Directory for output JSON")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Agents: {args.agents}")

    agents = build_agents(args.agents, args.checkpoint, device)
    result = evaluate(agents, args.n_games, args.agents, device, args.seed)
    print_results(result)

    os.makedirs(args.out_dir, exist_ok=True)
    ts       = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"eval_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Results saved → {out_path}")


if __name__ == "__main__":
    main()
