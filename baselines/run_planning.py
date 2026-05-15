"""
Open-Loop MCTS Planning Baseline for Puerto Rico RL Benchmark.
Highlights the Economic Planning Horizon challenge for search algorithms.
"""
import argparse
import time
import os
import sys
import copy
import random
import math
import numpy as np
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from env.pr_env import PuertoRicoEnv
from benchmark.metrics_collector import BenchmarkMetricsCollector

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="mcts_baseline")
    parser.add_argument("--simulations", type=int, default=1000)
    parser.add_argument("--ucb-c", type=float, default=1.414)
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--workers", type=int, default=38)
    return parser.parse_args()

class MaxNNode:
    def __init__(self, action=None, parent=None, num_players=3):
        self.action = action
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value_sums = np.zeros(num_players)

    def get_ucb(self, c_param, player_idx):
        if self.visits == 0:
            return float('inf')
        q_value = self.value_sums[player_idx] / self.visits
        explore = c_param * math.sqrt(math.log(self.parent.visits) / self.visits)
        return q_value + explore

class MCTSAgent:
    def __init__(self, num_players, simulations, ucb_c, max_depth=50):
        self.num_players = num_players
        self.simulations = simulations
        self.ucb_c = ucb_c
        self.max_depth = max_depth

    def search(self, root_env):
        root = MaxNNode(num_players=self.num_players)
        for _ in range(self.simulations):
            node = root
            env_clone = copy.deepcopy(root_env)
            
            # Determinization: Reshuffle hidden information (Plantation stack) to prevent cheating
            if env_clone.game.plantation_stack:
                random.shuffle(env_clone.game.plantation_stack)
            
            # 1. Selection & 2. Expansion
            while True:
                obs, _, term, trunc, _ = env_clone.last()
                done = term or trunc
                
                if done:
                    break
                    
                mask = obs["action_mask"]
                valid_actions = np.where(mask == 1)[0].tolist()
                if not valid_actions:
                    valid_actions = [15]
                    
                tried_actions = [c.action for c in node.children]
                untried = [a for a in valid_actions if a not in tried_actions]
                
                if untried:
                    action = random.choice(untried)
                    child = MaxNNode(action=action, parent=node, num_players=self.num_players)
                    node.children.append(child)
                    node = child
                    env_clone.step(action)
                    break
                else:
                    valid_children = [c for c in node.children if c.action in valid_actions]
                    if not valid_children:
                        break
                        
                    p_idx = int(env_clone.agent_selection.split("_")[1])
                    node = max(valid_children, key=lambda c: c.get_ucb(self.ucb_c, p_idx))
                    env_clone.step(node.action)
                    
            # 3. Simulation
            depth = 0
            while True:
                obs, _, term, trunc, _ = env_clone.last()
                done = term or trunc
                if done or depth >= self.max_depth:
                    break
                mask = obs["action_mask"]
                valid = np.where(mask == 1)[0]
                action = random.choice(valid) if len(valid) > 0 else 15
                env_clone.step(action)
                depth += 1
                
            # 4. Backpropagation
            scores = env_clone.game.get_scores()
            rewards = np.array([total_vp + tb * 0.0001 for total_vp, tb, _, _, _ in scores])
            
            while node is not None:
                node.visits += 1
                node.value_sums += rewards
                node = node.parent
                
        if not root.children:
            return 15
        best_child = max(root.children, key=lambda c: c.visits)
        return best_child.action

def run_single_episode(ep_idx, args):
    env = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    agent = MCTSAgent(3, args.simulations, args.ucb_c)
    
    env.reset()
    episode_length = 0
    final_info = None
    
    try:
        for agent_name in env.agent_iter():
            obs, reward, termination, truncation, info = env.last()
            
            if termination or truncation:
                if all(env.terminations.values()) or all(env.truncations.values()):
                    final_info = info
                env.step(None)
                continue
                
            episode_length += 1
            
            mask = obs["action_mask"]
            valid_actions = np.where(mask == 1)[0]
            if len(valid_actions) > 1:
                action = agent.search(env)
            else:
                action = valid_actions[0] if len(valid_actions) > 0 else 15
                
            env.step(action)
    except Exception as e:
        traceback.print_exc()
        raise e

    print(f"[Worker] Finished Episode {ep_idx+1} - Length: {episode_length}")
    return final_info, episode_length

if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.exp_name}_{int(time.time())}"
    collector = BenchmarkMetricsCollector(run_name)
    
    print(f"Starting MCTS Evaluation with {args.simulations} simulations per step...")
    print(f"Running {args.episodes} episodes in parallel using {min(args.episodes, args.workers)} workers...")
    
    start_time = time.time()
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_single_episode, i, args) for i in range(args.episodes)]
        
        for future in as_completed(futures):
            try:
                info, ep_length = future.result()
                if info is not None:
                    collector.add_episode_data(info, ep_length)
            except Exception as e:
                print(f"Episode failed with exception: {e}")
                traceback.print_exc()

    collector.save_report()

    # Save experiment config (MCTS has no learnable weights)
    import json
    save_dir = os.path.join(collector.output_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)
    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=4)
    print(f"MCTS config saved to {config_path}")

    elapsed = time.time() - start_time
    print(f"MCTS Evaluation completed in {elapsed:.2f} seconds.")
