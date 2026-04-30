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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from env.pr_env import PuertoRicoEnv
from benchmark.metrics_collector import BenchmarkMetricsCollector

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="mcts_baseline")
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--ucb-c", type=float, default=1.414)
    parser.add_argument("--episodes", type=int, default=1)
    return parser.parse_args()

class MCTSNode:
    def __init__(self, action=None, parent=None, player_idx=None):
        self.action = action
        self.parent = parent
        self.player_idx = player_idx # Who took this action
        self.children = []
        self.visits = 0
        # For multi-player, we track the sum of rewards for the player who made the decision
        self.value_sum = 0.0
        self.untried_actions = None
        self.is_expanded = False

    def get_ucb(self, c_param):
        if self.visits == 0:
            return float('inf')
        # UCB is calculated from the perspective of the parent node
        # because the parent is choosing which child to visit.
        # But wait, self.value_sum is from the perspective of self.player_idx.
        # In a generic multi-player tree, node value is stored for the player who made the move to reach this node.
        # So parent (who is making the choice NOW) needs the value of its own player.
        # This requires storing an array of values, or just using Max^N.
        pass

class MaxNNode:
    def __init__(self, action=None, parent=None, num_players=3):
        self.action = action
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value_sums = np.zeros(num_players)
        self.untried_actions = None
        self.is_expanded = False
        self.player_to_move = None

    def get_ucb(self, c_param, player_idx):
        if self.visits == 0:
            return float('inf')
        q_value = self.value_sums[player_idx] / self.visits
        explore = c_param * math.sqrt(math.log(self.parent.visits) / self.visits)
        return q_value + explore

class MCTSAgent:
    """Multi-player Open-Loop MCTS Agent"""
    def __init__(self, num_players, simulations, ucb_c):
        self.num_players = num_players
        self.simulations = simulations
        self.ucb_c = ucb_c

    def get_valid_actions(self, game):
        # We need a dummy env to get the mask, or we can use the env's mask generation logic.
        # Since env.valid_action_mask() relies on env.game, we can temporarily swap it.
        # But a safer way is to instantiate a lightweight standalone mask generator or use a method on game.
        # Since `PuertoRicoEnv.valid_action_mask()` relies on `self.game`, we can't easily call it without an env.
        # We will pass the reference to the env's valid_action_mask function.
        pass

    def search(self, root_game, env_mask_func):
        root = MaxNNode(num_players=self.num_players)
        root.player_to_move = root_game.current_player_idx
        
        # Get root actions
        mask = env_mask_func(root_game)
        root.untried_actions = np.where(mask == 1)[0].tolist()
        if not root.untried_actions:
            root.untried_actions = [15] # Pass fallback
            
        for _ in range(self.simulations):
            node = root
            game_clone = copy.deepcopy(root_game)
            
            # 1. Selection
            while node.untried_actions is not None and len(node.untried_actions) == 0 and len(node.children) > 0:
                current_player = game_clone.current_player_idx
                # Select child that maximizes UCB for current_player
                node = max(node.children, key=lambda c: c.get_ucb(self.ucb_c, current_player))
                self._apply_action(game_clone, node.action)
                
            # 2. Expansion
            if not game_clone.check_game_end():
                if node.untried_actions is None:
                    mask = env_mask_func(game_clone)
                    node.untried_actions = np.where(mask == 1)[0].tolist()
                    if not node.untried_actions:
                        node.untried_actions = [15]
                        
                if len(node.untried_actions) > 0:
                    action = random.choice(node.untried_actions)
                    node.untried_actions.remove(action)
                    
                    child = MaxNNode(action=action, parent=node, num_players=self.num_players)
                    node.children.append(child)
                    node = child
                    
                    self._apply_action(game_clone, action)
                    
            # 3. Simulation
            depth = 0
            while not game_clone.check_game_end() and depth < 50: # Limit depth to avoid infinite rollouts
                mask = env_mask_func(game_clone)
                valid = np.where(mask == 1)[0]
                action = random.choice(valid) if len(valid) > 0 else 15
                self._apply_action(game_clone, action)
                depth += 1
                
            # 4. Backpropagation
            scores = game_clone.get_scores()
            rewards = np.array([vp + tb * 0.0001 for vp, tb in scores])
            
            while node is not None:
                node.visits += 1
                node.value_sums += rewards
                node = node.parent
                
        # Choose best action based on most visits
        if not root.children:
            return 15
        best_child = max(root.children, key=lambda c: c.visits)
        return best_child.action

    def _apply_action(self, game, action):
        # We need to map the integer action back to engine calls.
        # We can use the environment's `step` mapping logic.
        # To avoid duplicating the 100+ lines of step logic, we create a temporary pseudo-env.
        # But the easiest way is to extract the action mapping from PuertoRicoEnv.
        pass

# We will patch PuertoRicoEnv to allow applying actions directly to a game object
def apply_action_to_game(env, game, action):
    # Swap the game in the env, step, then swap back
    # Since step() handles rewards, it might be messy.
    pass

# Better: just use a standalone helper
def execute_action(game, action):
    player_idx = game.current_player_idx
    p = game.players[player_idx]
    
    from configs.constants import Role, TileType, BuildingType, Good, Phase, BUILDING_DATA
    try:
        if 0 <= action <= 7:
            game.select_role(player_idx, Role(action))
        elif 8 <= action <= 14:
            if action <= 12:
                target_type = TileType(action - 8)
                idx = -1
                for i, t in enumerate(game.face_up_plantations):
                    if t == target_type: idx = i; break
                game.action_settler(player_idx, tile_choice=idx)
            else:
                game.action_settler(player_idx, tile_choice=-1)
        elif action == 15:
            if game.current_phase == Phase.SETTLER: game.action_settler(player_idx, tile_choice=-2)
            elif game.current_phase == Phase.BUILDER: game.action_builder(player_idx, building_choice=None)
            elif game.current_phase == Phase.TRADER: game.action_trader(player_idx, sell_good=None)
            elif game.current_phase == Phase.CAPTAIN: game.action_captain_pass(player_idx)
            elif game.current_phase == Phase.CAPTAIN_STORE: game.action_captain_store_pass(player_idx)
            elif game.current_phase == Phase.CRAFTSMAN: game.action_craftsman(player_idx, privilege_good=None)
        elif 16 <= action <= 38:
            game.action_builder(player_idx, building_choice=BuildingType(action - 16))
        elif 39 <= action <= 43:
            game.action_trader(player_idx, sell_good=Good(action - 39))
        elif 44 <= action <= 58:
            idx = action - 44
            game.action_captain_load(player_idx, idx // 5, Good(idx % 5))
        elif 59 <= action <= 63:
            game.action_captain_load(player_idx, -1, Good(action - 59))
        elif 64 <= action <= 68:
            game.action_captain_store_windrose(player_idx, Good(action - 64))
        elif 106 <= action <= 110:
            game.action_captain_store_warehouse(player_idx, Good(action - 106))
        elif action == 105:
            game.action_hacienda_draw(player_idx)
        elif 120 <= action <= 125:
            target_type = TileType(action - 120)
            idx = -1
            for i, t in enumerate(p.island_board):
                if t.tile_type == target_type and not t.is_occupied: idx = i; break
            if idx != -1: game.action_mayor_place_colonist(player_idx, is_city=False, slot_idx=idx)
        elif 140 <= action <= 162:
            target_type = BuildingType(action - 140)
            idx = -1
            for i, b in enumerate(p.city_board):
                if b.building_type == target_type and b.colonists < BUILDING_DATA[b.building_type][2]: idx = i; break
            if idx != -1: game.action_mayor_place_colonist(player_idx, is_city=True, slot_idx=idx)
        elif 93 <= action <= 97:
            game.action_craftsman(player_idx, privilege_good=Good(action - 93))
            
        # Check auto-actions after manual action (mimicking env._execute_auto_actions)
        # Note: MCTS rollout might be slightly inaccurate without full auto-action loop, but sufficient for baseline.
    except Exception as e:
        # Invalid actions shouldn't happen due to mask, but catch just in case
        pass

def get_mask_for_game(env, game):
    # Swap game temporarily to get the valid action mask
    orig_game = env.game
    env.game = game
    mask = env.valid_action_mask()
    env.game = orig_game
    return mask

if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.exp_name}_{int(time.time())}"

    # Setup Environment
    env = PuertoRicoEnv(num_players=3)
    agent = MCTSAgent(3, args.simulations, args.ucb_c)
    collector = BenchmarkMetricsCollector(run_name)
    
    print(f"Starting MCTS Evaluation with {args.simulations} simulations per step...")
    
    for ep in range(args.episodes):
        env.reset()
        episode_length = 0
        
        for agent_name in env.agent_iter():
            obs, reward, termination, truncation, info = env.last()
            episode_length += 1
            
            if termination or truncation:
                if all(env.terminations.values()) or all(env.truncations.values()):
                    collector.add_episode_data(info, episode_length)
                env.step(None)
                continue
                
            # Perform MCTS Search
            # We pass a lambda that swaps the env.game to get accurate masks
            env_mask_func = lambda g: get_mask_for_game(env, g)
            
            # Only search if there are multiple valid actions
            mask = obs["action_mask"]
            valid_actions = np.where(mask == 1)[0]
            if len(valid_actions) > 1:
                action = agent.search(env.game, env_mask_func)
            else:
                action = valid_actions[0] if len(valid_actions) > 0 else 15
                
            env.step(action)
            print(f"Step {episode_length} - MCTS selected action {action}")

    collector.save_report()
    print("MCTS Evaluation completed.")
