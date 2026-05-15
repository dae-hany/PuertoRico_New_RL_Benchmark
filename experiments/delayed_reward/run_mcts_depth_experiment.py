"""
MCTS Horizon Myopia Experiment
==============================

Evaluates MCTS Agents with varying rollout depths (10, 20, 50, 100, 200) to demonstrate
that Shallow MCTS suffers from Horizon Myopia in Extreme Delayed Reward environments.
Specifically, Shallow MCTS should exhibit a disproportionately high Shipping VP ratio
and low Building VP ratio compared to Deep MCTS, as it cannot see the long-term
benefits of building an economic engine.
"""

import argparse
import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from baselines.run_planning import MCTSAgent

NUM_PLAYERS = 3
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

def run_depth_evaluation(depth, n_games, n_simulations):
    results = {
        "win_rate": 0,
        "avg_total_vp": [],
        "shipping_vp": [],
        "building_vp": []
    }
    
    wins = 0
    t0 = time.time()
    
    agent = MCTSAgent(num_players=NUM_PLAYERS, simulations=n_simulations, ucb_c=1.4, max_depth=depth)
    
    for ep in range(n_games):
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
                
            mask = obs["action_mask"]
            valid_actions = np.where(mask == 1)[0]
            
            # Use MCTS
            if len(valid_actions) > 1:
                action = agent.search(env.unwrapped)
            else:
                action = int(valid_actions[0]) if len(valid_actions) > 0 else 15
                
            env.step(action)
            
        # Parse metrics
        if episode_metrics and "player_stats" in episode_metrics:
            p_stats = episode_metrics["player_stats"]
            scores = [s.get("total_vp", 0) for s in p_stats.values()]
            max_score = max(scores)
            
            # Since it's self play, average across all 3 players
            for s in p_stats.values():
                results["avg_total_vp"].append(s.get("total_vp", 0))
                results["shipping_vp"].append(s.get("shipping_vp", 0))
                results["building_vp"].append(s.get("building_vp", 0))
                
            # Count wins (distribute tie breakers)
            winners = [k for k, s in p_stats.items() if s.get("total_vp", 0) == max_score]
            wins += len(winners) / NUM_PLAYERS # expected value across 3 agents
            
        print(f"  [Depth {depth}] Game {ep + 1}/{n_games} completed.")
        
    print(f"[Depth {depth}] Total time: {time.time() - t0:.1f}s")
    
    return {
        "win_rate": float(wins / n_games),
        "total_vp_mean": float(np.mean(results["avg_total_vp"])),
        "shipping_vp_mean": float(np.mean(results["shipping_vp"])),
        "building_vp_mean": float(np.mean(results["building_vp"]))
    }

def plot_results(data, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    depths = sorted([int(k) for k in data.keys()])
    labels = [f"Depth {d}" for d in depths]
    
    shipping = [data[str(d)]["shipping_vp_mean"] for d in depths]
    building = [data[str(d)]["building_vp_mean"] for d in depths]
    total = [data[str(d)]["total_vp_mean"] for d in depths]
    
    # 1. Stacked Bar for VP Breakdown (Horizon Myopia)
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8F8F8")
    for sp in ax.spines.values(): sp.set_edgecolor("#CCCCCC")
    
    x = np.arange(len(labels))
    width = 0.6
    
    ax.bar(x, shipping, width, label="Shipping VP (Short-term)", color="#4C9BE8", edgecolor="white")
    ax.bar(x, building, width, bottom=shipping, label="Building VP (Long-term)", color="#E8714C", edgecolor="white")
    
    for i, v in enumerate(total):
        ax.text(i, v + 1, f"Total\n{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
        
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_title("MCTS Horizon Myopia: VP Breakdown by Rollout Depth\n"
                 "(Shallow depths over-index on Short-term Shipping)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Average Victory Points (VP)", fontsize=12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=11)
    
    out_path = os.path.join(output_dir, "mcts_horizon_myopia_vp.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"VP Breakdown plot saved to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-games", type=int, default=100, help="Evaluation episodes per depth")
    parser.add_argument("--simulations", type=int, default=20, help="MCTS n_simulations")
    args = parser.parse_args()
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    depths_to_test = [10, 20, 50, 100, 200]
    
    results = {}
    print(f"Starting MCTS Horizon Myopia Experiment ({args.n_games} games per depth, {args.simulations} sims/step)")
    
    for d in depths_to_test:
        print(f"\n--- Testing Depth {d} ---")
        res = run_depth_evaluation(d, args.n_games, args.simulations)
        results[str(d)] = res
        
    json_path = os.path.join(RESULTS_DIR, "mcts_depth_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {json_path}")
    
    plot_results(results, RESULTS_DIR)

if __name__ == "__main__":
    main()
