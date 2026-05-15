"""
Indirect Interference (Resource Wasted) Experiment for Puerto Rico RL Benchmark
================================================================

This experiment quantifies the indirect interference (bottlenecks) in Puerto Rico.
We measure 3 components:
1. Blocked Production (supply empty)
2. Blocked Trading (trading house full/duplicate)
3. Wasted Goods (no capacity at the end of captain phase)

We compare Self-play among:
- 3 Random Agents
- 3 ActionValueAgents (Heuristic)
- 3 MCTSAgents
- 3 PPOAgents
"""

import argparse
import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.action_value_agent import ActionValueAgent
from baselines.run_planning import MCTSAgent
from baselines.evaluate_vs_random import load_agent, select_trained_action, select_random_action

NUM_PLAYERS = 3
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

def run_group(group_name, agent_or_path, n_games, device):
    results = {
        "blocked_production": [],
        "blocked_trading": [],
        "wasted_goods": []
    }
    
    t0 = time.time()
    for ep in range(n_games):
        base_env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
        env = CleanRLAECWrapper(base_env)
        
        if group_name == "ActionValueAgent":
            agent_or_path.set_env(base_env)
            
        env.reset()
        
        episode_metrics = None
        
        for agent_name in env.agent_iter():
            obs, reward, termination, truncation, info = env.last()
            
            if termination or truncation:
                if episode_metrics is None and "episode_metrics" in info:
                    episode_metrics = info["episode_metrics"]
                env.step(None)
                continue
                
            mask = obs["action_mask"]
            
            if group_name == "Random":
                action = select_random_action(mask)
            elif group_name == "ActionValueAgent":
                flat_obs = obs["observation"]
                obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
                mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
                action_t, _, _, _ = agent_or_path.get_action_and_value(obs_t, mask_t)
                action = int(action_t.item())
            elif group_name == "MCTSAgent":
                action = agent_or_path.search(env.unwrapped)
            elif group_name == "PPO":
                flat_obs = obs["observation"]
                action = select_trained_action(agent_or_path, "PPO", flat_obs, mask, device)
                
            env.step(action)
            
        dc = episode_metrics.get("detailed_contention", {}) if episode_metrics else {}
        results["blocked_production"].append(dc.get("blocked_production", 0))
        results["blocked_trading"].append(dc.get("blocked_trading", 0))
        results["wasted_goods"].append(dc.get("wasted_goods", 0))
        
        if (ep + 1) % 100 == 0:
            print(f"  [{group_name}] {ep + 1}/{n_games} games completed.")
            
    print(f"[{group_name}] Total time: {time.time() - t0:.1f}s")
    
    return {
        "n_games": n_games,
        "blocked_production_mean": float(np.mean(results["blocked_production"])),
        "blocked_production_std": float(np.std(results["blocked_production"])),
        "blocked_trading_mean": float(np.mean(results["blocked_trading"])),
        "blocked_trading_std": float(np.std(results["blocked_trading"])),
        "wasted_goods_mean": float(np.mean(results["wasted_goods"])),
        "wasted_goods_std": float(np.std(results["wasted_goods"])),
        "raw_data": results
    }

def plot_results(groups, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    labels = list(groups.keys())
    
    metrics = {
        "Blocked Production": ("blocked_production_mean", "blocked_production_std", "#4C9BE8"),
        "Blocked Trading": ("blocked_trading_mean", "blocked_trading_std", "#E8714C"),
        "Wasted Goods": ("wasted_goods_mean", "wasted_goods_std", "#4CE871")
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Resource Wasted Index (Bottleneck Penalty) by Agent Skill Level\n"
                 "(Lower is Better. Shows Strategic Avoidance of Inefficiency)",
                 fontsize=14, fontweight="bold")
                 
    for i, (metric_name, (mean_key, std_key, color)) in enumerate(metrics.items()):
        ax = axes[i]
        ax.set_facecolor("#F8F8F8")
        for sp in ax.spines.values(): sp.set_edgecolor("#CCCCCC")
        
        means = [groups[g][mean_key] for g in labels]
        stds = [groups[g][std_key] for g in labels]
        
        x = np.arange(len(labels))
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=color, edgecolor="white", alpha=0.85)
        
        for bar, mean_val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, mean_val + 0.5, f"{mean_val:.1f}", 
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
                    
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10, rotation=15)
        ax.set_title(f"{metric_name} per Game", fontsize=12, fontweight="bold")
        ax.set_ylabel("Count", fontsize=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
        ax.set_axisbelow(True)
        
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "interference_index_comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Plot saved to {plot_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-games", type=int, default=1000)
    parser.add_argument("--ppo-checkpoint", type=str, default=None)
    args = parser.parse_args()
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    groups = {}
    
    # 1. Random
    print("Evaluating Random...")
    groups["Random"] = run_group("Random", None, args.n_games, device)
    
    # 2. ActionValueAgent
    print("\nEvaluating ActionValueAgent...")
    ava = ActionValueAgent()
    groups["ActionValueAgent"] = run_group("ActionValueAgent", ava, args.n_games, device)
    
    # 3. PPO
    if args.ppo_checkpoint:
        print(f"\nEvaluating PPO (from {args.ppo_checkpoint})...")
        ppo_agent, _, _, _ = load_agent(args.ppo_checkpoint, device)
        groups["PPO"] = run_group("PPO", ppo_agent, args.n_games, device)
    else:
        print("\nSkipping PPO (no checkpoint provided).")
        
    # 4. MCTS
    # MCTS takes a very long time for self-play. We cap it to a smaller number if needed.
    mcts_games = min(args.n_games, 200) 
    print(f"\nEvaluating MCTSAgent... (capped at {mcts_games} games due to high compute cost)")
    mcts = MCTSAgent(num_players=NUM_PLAYERS, simulations=10, ucb_c=1.4)
    groups["MCTSAgent"] = run_group("MCTSAgent", mcts, mcts_games, device)
    
    # Save JSON
    # Remove raw_data before saving main summary
    summary_data = {}
    for g, metrics in groups.items():
        summary_data[g] = {k: v for k, v in metrics.items() if k != "raw_data"}
        
    json_path = os.path.join(RESULTS_DIR, "interference_index_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_data, f, indent=4)
    print(f"\nResults saved to {json_path}")
    
    # Plot
    plot_results(groups, RESULTS_DIR)

if __name__ == "__main__":
    main()
