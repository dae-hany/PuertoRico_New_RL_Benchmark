"""
MCTS Planning Baseline for Puerto Rico RL Benchmark.
Highlights the Economic Planning Horizon challenge for search algorithms.
"""
import argparse
import time
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from env.pr_env import PuertoRicoEnv
from benchmark.metrics_collector import BenchmarkMetricsCollector

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="mcts_baseline")
    parser.add_argument("--simulations", type=int, default=100)
    return parser.parse_args()

class MCTSAgent:
    """Skeleton for Monte Carlo Tree Search Agent"""
    def __init__(self, simulations):
        self.simulations = simulations

    def get_action(self, env_state, valid_actions):
        # TODO: Implement full MCTS logic utilizing env.game clone
        # For now, return random valid action
        import random
        if len(valid_actions) == 0:
            return 15 # Pass
        return random.choice(valid_actions)

if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.exp_name}_{int(time.time())}"

    # Setup Environment
    env = PuertoRicoEnv(num_players=3)
    agent = MCTSAgent(args.simulations)
    collector = BenchmarkMetricsCollector(run_name)
    
    # Evaluation Loop Skeleton
    env.reset()
    
    step = 0
    episode_length = 0
    episodes = 0
    
    for agent_name in env.agent_iter():
        obs, reward, termination, truncation, info = env.last()
        episode_length += 1
        
        if termination or truncation:
            if all(env.terminations.values()) or all(env.truncations.values()):
                collector.add_episode_data(info, episode_length)
                episode_length = 0
                episodes += 1
                if episodes >= 5: # Run 5 evaluation episodes
                    break
            env.step(None)
            continue
            
        # Extract valid actions from PettingZoo Dict space
        import numpy as np
        mask = obs["action_mask"]
        valid_actions = np.where(mask == 1)[0]
        
        action = agent.get_action(env.game, valid_actions)
        env.step(action)
        
    collector.save_report()
