"""
eval_baselines.py — Puerto Rico Benchmark Baseline Evaluation

Exp-0: Sanity Check   (Random × 3, 20 ep)
Exp-1: Random Baseline (Random × 3, 1000 ep)
Exp-2: MCTS Strength   (IS-MCTS vs Random×2 / ActionValue×2, 300 ep each)
Exp-5: Final Comparison (trained PPO/DQN vs ActionValue×2, 500 ep)

Usage:
  python experiments/eval_baselines.py --exp 0
  python experiments/eval_baselines.py --exp 1
  python experiments/eval_baselines.py --exp 2
  python experiments/eval_baselines.py --exp 5 \\
      --ppo_ckpt results/exp3_ppo/checkpoints/ckpt_final.pt \\
      --dqn_ckpt results/exp4_dqn/checkpoints/ckpt_final.pt
"""

import argparse
import json
import os
import sys
import time
from typing import List, Dict, Any

import numpy as np
import torch

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.heuristic_bots import RandomBot
from agents.action_value_agent import ActionValueAgent
from agents.is_mcts_agent import ISMCTSAgent
from agents.ppo_agent import PPOAgent
from agents.dqn_agent import DoubleDQNAgent
from configs.constants import Role

OBS_DIM = 293   # 3-player flattened observation size
ACT_DIM = 200

# ── helpers ───────────────────────────────────────────────────────────────────

def _make_env(seed: int | None = None) -> CleanRLAECWrapper:
    env = PuertoRicoEnv(num_players=3, random_seed_mode=(seed is not None),
                        fixed_seed=seed if seed is not None else 42)
    return CleanRLAECWrapper(env)


def _get_action(agent, obs_flat: np.ndarray, mask: np.ndarray,
                device: str) -> int:
    obs_t  = torch.FloatTensor(obs_flat).unsqueeze(0).to(device)
    mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)
    result = agent.get_action_and_value(obs_t, mask_t)
    return int(result[0].item())


def run_episode(
    env: CleanRLAECWrapper,
    agents: List,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run one complete episode. Returns episode statistics."""
    env.reset()
    episode_steps = 0

    while env.agents:
        agent_name = env.agent_selection
        term = env.terminations.get(agent_name, False)
        trunc = env.truncations.get(agent_name, False)

        if term or trunc:
            env.step(None)
            continue

        obs  = env.observe(agent_name)
        flat = obs["observation"]
        mask = obs["action_mask"]
        p_idx = env.unwrapped.agent_name_mapping[agent_name]
        agent = agents[p_idx]

        # Env reference for stateful agents
        if hasattr(agent, "set_env"):
            agent.set_env(env.unwrapped)

        action = _get_action(agent, flat, mask, device)
        env.step(action)
        episode_steps += 1

    # Collect terminal info from the underlying env
    base_env = env.unwrapped
    scores = base_env.game.get_scores()
    metrics = base_env.episode_metrics

    best_vp = max(s[0] for s in scores)
    best_tb = max(s[1] for s in scores if s[0] == best_vp)
    winners = [i for i, s in enumerate(scores)
               if s[0] == best_vp and s[1] == best_tb]

    return {
        "winner": winners[0] if len(winners) == 1 else -1,  # -1 = tie
        "winners": winners,
        "total_vp":  [s[0] for s in scores],
        "shipping_vp": [s[2] for s in scores],
        "building_vp": [s[3] for s in scores],
        "bonus_vp":    [s[4] for s in scores],
        "role_selections": metrics.get("role_selections", {}),
        "episode_steps": episode_steps,
    }


def evaluate(
    agents: List,
    n_episodes: int,
    label: str = "",
    device: str = "cpu",
    seed_offset: int = 0,
) -> Dict[str, Any]:
    """Run n_episodes and return aggregated statistics."""
    wins    = [0] * len(agents)
    vp_all  = [[] for _ in range(len(agents))]
    role_counts: Dict[str, int] = {}
    ep_lens = []

    t0 = time.time()
    for ep in range(n_episodes):
        env = _make_env(seed=ep + seed_offset)
        stats = run_episode(env, agents, device=device)

        for w in stats["winners"]:
            wins[w] += 1.0 / len(stats["winners"])
        for i, vp in enumerate(stats["total_vp"]):
            vp_all[i].append(vp)
        ep_lens.append(stats["episode_steps"])

        for role, cnt in stats["role_selections"].items():
            role_counts[role] = role_counts.get(role, 0) + cnt

        if (ep + 1) % max(1, n_episodes // 10) == 0:
            elapsed = time.time() - t0
            print(f"  [{label}] {ep+1}/{n_episodes} ep | "
                  f"elapsed {elapsed:.0f}s")

    total_games = n_episodes
    win_rates = [w / total_games for w in wins]

    # Role selection entropy
    total_roles = sum(role_counts.values()) or 1
    role_probs = {r: c / total_roles for r, c in role_counts.items()}
    entropy = -sum(p * np.log(p + 1e-12) for p in role_probs.values())

    return {
        "n_episodes": n_episodes,
        "win_rates":  win_rates,
        "mean_vp":    [float(np.mean(v)) for v in vp_all],
        "std_vp":     [float(np.std(v))  for v in vp_all],
        "mean_ep_len": float(np.mean(ep_lens)),
        "std_ep_len":  float(np.std(ep_lens)),
        "role_dist":  role_probs,
        "role_entropy": float(entropy),
        "elapsed_s":  time.time() - t0,
    }


# ── experiments ───────────────────────────────────────────────────────────────

def exp0_sanity(device: str):
    print("\n═══ Exp-0: Sanity Check ═══")
    agents = [RandomBot() for _ in range(3)]
    result = evaluate(agents, n_episodes=20, label="Exp-0", device=device)
    _print_summary(result, agent_labels=["Random_0","Random_1","Random_2"])
    _save(result, "results/exp1_random_baseline", "exp0_sanity.json")


def exp1_random(device: str):
    print("\n═══ Exp-1: Random Baseline ═══")
    agents = [RandomBot() for _ in range(3)]
    result = evaluate(agents, n_episodes=1000, label="Exp-1", device=device)
    _print_summary(result, agent_labels=["Random_0","Random_1","Random_2"])
    _save(result, "results/exp1_random_baseline", "summary.json")


def exp2_mcts(device: str):
    print("\n═══ Exp-2a: MCTS vs Random ═══")
    mcts = ISMCTSAgent(num_simulations=100, num_determinizations=5,
                       max_rollout_steps=1500)
    agents_a = [mcts, RandomBot(), RandomBot()]
    r_a = evaluate(agents_a, n_episodes=300, label="MCTS-vs-Random", device=device)
    _print_summary(r_a, agent_labels=["IS-MCTS","Random_1","Random_2"])
    _save(r_a, "results/exp2_mcts_strength", "mcts_vs_random.json")

    print("\n═══ Exp-2b: MCTS vs ActionValueAgent ═══")
    mcts2 = ISMCTSAgent(num_simulations=100, num_determinizations=5,
                        max_rollout_steps=1500)
    agents_b = [mcts2, ActionValueAgent(), ActionValueAgent()]
    r_b = evaluate(agents_b, n_episodes=300, label="MCTS-vs-AVA", device=device)
    _print_summary(r_b, agent_labels=["IS-MCTS","AVAgent_1","AVAgent_2"])
    _save(r_b, "results/exp2_mcts_strength", "mcts_vs_ava.json")


def exp5_final(ppo_ckpt: str, dqn_ckpt: str, device: str):
    print("\n═══ Exp-5: Final Comparison ═══")
    os.makedirs("results/exp5_final_eval", exist_ok=True)

    def load_ppo(path):
        agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM)
        ckpt = torch.load(path, map_location=device)
        agent.load_state_dict(ckpt["model_state"])
        agent.eval()
        return agent.to(device)

    def load_dqn(path):
        agent = DoubleDQNAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM)
        ckpt = torch.load(path, map_location=device)
        agent.load_state_dict(ckpt["model_state"])
        agent.eval()
        return agent.to(device)

    matchups = []

    if ppo_ckpt and os.path.exists(ppo_ckpt):
        ppo = load_ppo(ppo_ckpt)
        matchups.append(("PPO-vs-AVA", [ppo, ActionValueAgent(), ActionValueAgent()]))
    else:
        print("  [skip] PPO checkpoint not found:", ppo_ckpt)

    if dqn_ckpt and os.path.exists(dqn_ckpt):
        dqn = load_dqn(dqn_ckpt)
        matchups.append(("DQN-vs-AVA", [dqn, ActionValueAgent(), ActionValueAgent()]))
    else:
        print("  [skip] DQN checkpoint not found:", dqn_ckpt)

    mcts = ISMCTSAgent(num_simulations=100, num_determinizations=5,
                       max_rollout_steps=1500)
    matchups.append(("MCTS-vs-AVA",   [mcts,        ActionValueAgent(), ActionValueAgent()]))
    matchups.append(("Random-vs-AVA", [RandomBot(),  ActionValueAgent(), ActionValueAgent()]))

    if ppo_ckpt and dqn_ckpt and os.path.exists(ppo_ckpt) and os.path.exists(dqn_ckpt):
        matchups.append(("PPO-vs-DQN-vs-AVA",
                         [load_ppo(ppo_ckpt), load_dqn(dqn_ckpt), ActionValueAgent()]))

    all_results = {}
    for label, agents in matchups:
        print(f"\n  {label} …")
        r = evaluate(agents, n_episodes=500, label=label, device=device, seed_offset=9000)
        all_results[label] = r
        _save(r, "results/exp5_final_eval", f"{label.lower().replace('-','_')}.json")

    _save(all_results, "results/exp5_final_eval", "comparison_summary.json")
    print("\n✓ Exp-5 complete → results/exp5_final_eval/")


# ── utils ─────────────────────────────────────────────────────────────────────

def _print_summary(result: Dict, agent_labels: List[str]):
    print(f"\n  Episodes : {result['n_episodes']}")
    print(f"  Ep len   : {result['mean_ep_len']:.1f} ± {result['std_ep_len']:.1f} steps")
    print(f"  Role entropy: {result['role_entropy']:.4f} nats")
    for i, lbl in enumerate(agent_labels):
        print(f"  {lbl:<18} | win_rate={result['win_rates'][i]:.3f} | "
              f"VP={result['mean_vp'][i]:.1f}±{result['std_vp'][i]:.1f}")
    top_roles = sorted(result["role_dist"].items(), key=lambda x: -x[1])[:3]
    print(f"  Top roles: {top_roles}")


def _save(data: Any, folder: str, filename: str):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  ✓ Saved → {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Puerto Rico Baseline Evaluator")
    p.add_argument("--exp",      type=int, required=True,
                   choices=[0, 1, 2, 5],
                   help="Experiment to run: 0=Sanity, 1=Random, 2=MCTS, 5=Final")
    p.add_argument("--ppo_ckpt", type=str, default="",
                   help="[Exp-5] Path to PPO checkpoint (.pt)")
    p.add_argument("--dqn_ckpt", type=str, default="",
                   help="[Exp-5] Path to DQN checkpoint (.pt)")
    p.add_argument("--device",   type=str, default="auto",
                   help="Device: auto|cpu|cuda")
    return p.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Device: {device}")

    os.chdir(ROOT)  # ensure relative paths resolve from project root

    if args.exp == 0:
        exp0_sanity(device)
    elif args.exp == 1:
        exp1_random(device)
    elif args.exp == 2:
        exp2_mcts(device)
    elif args.exp == 5:
        exp5_final(args.ppo_ckpt, args.dqn_ckpt, device)


if __name__ == "__main__":
    main()
