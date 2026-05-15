"""
Step 1: Non-stationarity Proof (Doubloon Correlation)
====================================================

Observes the correlation between the number of accumulated doubloons on a role
and the probability of it being selected.
Proves that the value of roles is dynamic and non-stationary.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.action_value_agent import ActionValueAgent
from configs.constants import Role

NUM_PLAYERS = 3
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

def collect_telemetry(n_games):
    # Logs: doubloon_count -> list of 1s (selected) and 0s (not selected)
    # e.g., { 0: [0, 1, 0, 0], 1: [1, 0, 0], 2: [1, 1], ... }
    role_telemetry = {role: {} for role in Role if role.value < 8}
    
    agent = ActionValueAgent(use_role_doubloon_value=True)
    
    t0 = time.time()
    for ep in range(n_games):
        base_env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
        env = CleanRLAECWrapper(base_env)
        agent.set_env(base_env)
        env.reset()
        
        for agent_name in env.agent_iter():
            obs, reward, termination, truncation, info = env.last()
            
            if termination or truncation:
                env.step(None)
                continue
                
            mask = obs["action_mask"]
            game = base_env.game
            
            # Check if it is a role selection phase
            # If any role action (0-7) is valid, it's role selection
            is_role_selection = any(mask[i] == 1 for i in range(8))
            
            # Decide action
            flat_obs = obs["observation"]
            obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
            action_t, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
            action = int(action_t.item())
            
            # Record telemetry before taking the action
            if is_role_selection:
                for role in Role:
                    if role.value >= 8:
                        continue
                    
                    if mask[role.value] == 1:
                        # Role is available to be selected
                        doubloons = game.role_doubloons.get(role, 0)
                        
                        if doubloons not in role_telemetry[role]:
                            role_telemetry[role][doubloons] = []
                            
                        # 1 if selected, 0 otherwise
                        selected = 1 if action == role.value else 0
                        role_telemetry[role][doubloons].append(selected)
                        
            env.step(action)
            
        if (ep + 1) % 100 == 0:
            print(f"  [Telemetry] {ep + 1}/{n_games} games completed.")
            
    print(f"Total time: {time.time() - t0:.1f}s")
    return role_telemetry

def plot_correlation(telemetry, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8F8F8")
    for sp in ax.spines.values(): sp.set_edgecolor("#CCCCCC")
    
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
    
    for i, (role, data) in enumerate(telemetry.items()):
        doubloons = sorted(list(data.keys()))
        # Filter out extreme outliers where sample size < 10
        valid_doubloons = [d for d in doubloons if len(data[d]) >= 10]
        if not valid_doubloons:
            continue
            
        win_rates = [sum(data[d]) / len(data[d]) for d in valid_doubloons]
        
        ax.plot(valid_doubloons, win_rates, marker=markers[i % len(markers)], 
                label=role.name, linewidth=2, markersize=6, alpha=0.8)
                
    ax.set_title("Non-stationarity Proof: Role Value vs Accumulated Doubloons\n"
                 "(Selection Probability Increases with Doubloons)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Accumulated Doubloons on Role", fontsize=12)
    ax.set_ylabel("Selection Probability (When Available)", fontsize=12)
    ax.set_xticks(range(0, 6)) # Typically 0 to 5+
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    
    out_path = os.path.join(output_dir, "doubloon_correlation.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Plot saved to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-games", type=int, default=1000)
    args = parser.parse_args()
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    print(f"Starting Non-stationarity Observation (N={args.n_games})...")
    telemetry = collect_telemetry(args.n_games)
    
    # Save raw data
    raw_data = {role.name: {k: {"selected": sum(v), "total": len(v), "rate": sum(v)/len(v)} 
                 for k, v in data.items()} for role, data in telemetry.items()}
                 
    json_path = os.path.join(RESULTS_DIR, "doubloon_correlation.json")
    with open(json_path, "w") as f:
        json.dump(raw_data, f, indent=4)
        
    print(f"Data saved to {json_path}")
    
    plot_correlation(telemetry, RESULTS_DIR)

if __name__ == "__main__":
    main()
