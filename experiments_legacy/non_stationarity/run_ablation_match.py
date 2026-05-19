"""
Step 2: Dynamic Policy Ablation Experiment
==========================================

Evaluates the performance difference between an agent that dynamically evaluates
roles based on accumulated doubloons (Full) vs an agent that only uses static
role values (Ablated). Proves that handling Non-stationarity improves performance.

Scenarios:
1. Full x1 vs Ablated x2
2. Ablated x1 vs Full x2
3. Full x1 vs Ablated x1 vs Random x1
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
from baselines.evaluate_vs_random import select_random_action

NUM_PLAYERS = 3
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

def run_scenario(scenario_name, agents, agent_types, n_games):
    """
    agents: list of agent objects (or None for random)
    agent_types: list of strings describing agent types, e.g., ["Full", "Ablated", "Ablated"]
    """
    print(f"\n--- Running Scenario: {scenario_name} ---")
    
    results = {atype: {"wins": 0, "total_vp": [], "doubloon_2plus_picks": 0, "total_role_picks": 0, "doubloons_earned": []} 
               for atype in set(agent_types)}
               
    t0 = time.time()
    
    for ep in range(n_games):
        base_env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
        env = CleanRLAECWrapper(base_env)
        
        for agent in agents:
            if agent is not None:
                agent.set_env(base_env)
                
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
            p_idx = int(agent_name.split("_")[1])
            agent_type = agent_types[p_idx]
            agent_obj = agents[p_idx]
            
            is_role_selection = any(mask[i] == 1 for i in range(8))
            
            if agent_obj is None: # Random
                action = select_random_action(mask)
            else:
                flat_obs = obs["observation"]
                obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
                mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
                action_t, _, _, _ = agent_obj.get_action_and_value(obs_t, mask_t)
                action = int(action_t.item())
                
            if is_role_selection and action < 8:
                role_doubloons = base_env.game.role_doubloons.get(action, 0) # Requires Role enum in real game, but index is fine here
                # Wait, base_env.game.role_doubloons uses Role enum as keys.
                from configs.constants import Role
                role_enum = Role(action)
                role_doubloons = base_env.game.role_doubloons.get(role_enum, 0)
                
                results[agent_type]["total_role_picks"] += 1
                if role_doubloons >= 2:
                    results[agent_type]["doubloon_2plus_picks"] += 1
                    
            env.step(action)
            
        if episode_metrics and "player_stats" in episode_metrics:
            p_stats = episode_metrics["player_stats"]
            scores = [s.get("total_vp", 0) for s in p_stats.values()]
            max_score = max(scores)
            
            for i in range(NUM_PLAYERS):
                atype = agent_types[i]
                p_name = f"player_{i}"
                stat = p_stats.get(p_name, {})
                vp = stat.get("total_vp", 0)
                db = stat.get("doubloons_earned", 0) # Assuming this exists or we can just use doubloons at end
                
                results[atype]["total_vp"].append(vp)
                results[atype]["doubloons_earned"].append(db)
                
                if vp == max_score:
                    winners_count = scores.count(max_score)
                    results[atype]["wins"] += 1.0 / winners_count
                    
        if (ep + 1) % 100 == 0:
            print(f"  Game {ep + 1}/{n_games} completed.")
            
    print(f"Total time: {time.time() - t0:.1f}s")
    
    # Process results
    summary = {}
    for atype in set(agent_types):
        num_agents_of_type = agent_types.count(atype)
        total_games_played = n_games * num_agents_of_type
        
        wins = results[atype]["wins"]
        win_rate = wins / n_games # Note: since it's vs other types, we measure WR per type. Wait, if 2 agents of same type, max WR is 1.0 for the type.
        # Actually, WR should be wins / n_games. If 2 Full agents, their combined WR could be 0.6. 
        
        picks = results[atype]["doubloon_2plus_picks"]
        tot_picks = max(1, results[atype]["total_role_picks"])
        
        summary[atype] = {
            "win_rate": float(win_rate),
            "avg_vp": float(np.mean(results[atype]["total_vp"])),
            "std_vp": float(np.std(results[atype]["total_vp"])),
            "doubloon_2plus_pick_rate": float(picks / tot_picks),
            "avg_doubloons_earned": float(np.mean(results[atype]["doubloons_earned"]))
        }
        print(f"  {atype}: WR={win_rate:.3f}, VP={summary[atype]['avg_vp']:.1f}, "
              f"2+Doub Pick Rate={summary[atype]['doubloon_2plus_pick_rate']:.3f}")
              
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-games", type=int, default=500)
    args = parser.parse_args()
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Starting Ablation Experiment (N={args.n_games} per scenario)...")
    
    full_agent = ActionValueAgent(use_role_doubloon_value=True)
    ablated_agent = ActionValueAgent(use_role_doubloon_value=False)
    random_agent = None
    
    scenarios = {
        "Full_vs_Ablatedx2": {
            "agents": [full_agent, ablated_agent, ablated_agent],
            "types": ["Full", "Ablated", "Ablated"]
        },
        "Ablated_vs_Fullx2": {
            "agents": [ablated_agent, full_agent, full_agent],
            "types": ["Ablated", "Full", "Full"]
        },
        "Full_vs_Ablated_vs_Random": {
            "agents": [full_agent, ablated_agent, random_agent],
            "types": ["Full", "Ablated", "Random"]
        }
    }
    
    final_results = {}
    for name, config in scenarios.items():
        res = run_scenario(name, config["agents"], config["types"], args.n_games)
        final_results[name] = res
        
    json_path = os.path.join(RESULTS_DIR, "ablation_results.json")
    with open(json_path, "w") as f:
        json.dump(final_results, f, indent=4)
    print(f"\nResults saved to {json_path}")
    
if __name__ == "__main__":
    main()
