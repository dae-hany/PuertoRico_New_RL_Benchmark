import os
import sys
import copy
import logging
from flask import Flask, request, jsonify, send_from_directory
import numpy as np
import torch

# Ensure current directory is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env.pr_env import PuertoRicoEnv
from configs.constants import (
    Phase, Role, Good, TileType, BuildingType, BUILDING_DATA
)
from utils.env_wrappers import flatten_dict_observation
from agents.heuristic_bots import RandomBot
from agents.factory_rule_based_agent import FactoryRuleBasedAgent
from agents.shipping_rush_agent import ShippingRushAgent
from agents.trade_building_agent import TradeBuildingAgent

# Disable Flask logger noise
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

app = Flask(__name__, static_folder='static', static_url_path='')

# Global Game States
game_env = None
player_types = []  # List of 'human' or 'ai_random', 'ai_factory', 'ai_shipping', 'ai_trade'
game_log = []      # Event logs in English
undo_stack = []    # History of (env_copy, log_copy, chosen_roles_copy) for Undo functionality
last_phase = None  # To track phase changes in log
chosen_roles = {}  # Mapping from Role name to player index (int)

# Instantiate Bot Models
BOT_MODELS = {
    "ai_random": RandomBot(),
    "ai_factory": FactoryRuleBasedAgent(),
    "ai_shipping": ShippingRushAgent(),
    "ai_trade": TradeBuildingAgent()
}

def get_action_description(player_idx, action_idx, env):
    """Generates a text description of the action in English."""
    try:
        if 0 <= action_idx <= 7:
            role_name = Role(action_idx).name
            return f"Player {player_idx} selected role {role_name}."
        
        elif 8 <= action_idx <= 12:
            tile_name = TileType(action_idx - 8).name
            return f"Player {player_idx} drafted plantation {tile_name}."
            
        elif action_idx == 13:
            return f"Player {player_idx} drafted a Quarry tile."
            
        elif action_idx == 15:
            phase = env.game.current_phase
            phase_name = phase.name if phase is not None else "Unknown"
            return f"Player {player_idx} passed in {phase_name} phase."
            
        elif 16 <= action_idx <= 38:
            b_type = BuildingType(action_idx - 16).name
            return f"Player {player_idx} built {b_type}."
            
        elif 39 <= action_idx <= 43:
            g_type = Good(action_idx - 39).name
            return f"Player {player_idx} sold {g_type} to Trading House."
            
        elif 44 <= action_idx <= 58:
            idx = action_idx - 44
            ship_idx = idx // 5
            g_type = Good(idx % 5).name
            return f"Player {player_idx} loaded {g_type} onto Cargo Ship {ship_idx + 1}."
            
        elif 59 <= action_idx <= 63:
            g_type = Good(action_idx - 59).name
            return f"Player {player_idx} loaded {g_type} via Wharf."
            
        elif action_idx == 105:
            return f"Player {player_idx} used Hacienda to draw an extra plantation from the stack."
            
        elif 64 <= action_idx <= 68:
            g_type = Good(action_idx - 64).name
            return f"Player {player_idx} stored 1 barrel of {g_type} on Windrose."
            
        elif 106 <= action_idx <= 110:
            g_type = Good(action_idx - 106).name
            return f"Player {player_idx} stored {g_type} in Warehouse."
            
        elif 120 <= action_idx <= 125:
            tile_name = TileType(action_idx - 120).name
            return f"Player {player_idx} placed a colonist on {tile_name} plantation."
            
        elif 140 <= action_idx <= 162:
            b_type = BuildingType(action_idx - 140).name
            return f"Player {player_idx} placed a colonist on {b_type} building."
            
        elif 93 <= action_idx <= 97:
            g_type = Good(action_idx - 93).name
            return f"Player {player_idx} chose {g_type} as Craftsman privilege."
            
        return f"Player {player_idx} executed action {action_idx}."
    except Exception as e:
        return f"Player {player_idx} executed action {action_idx} (Error describing: {str(e)})."

def check_phase_transition(env):
    """Checks if the game phase has changed and logs it."""
    global last_phase, game_log
    current_phase = env.game.current_phase
    if current_phase != last_phase:
        if current_phase is not None:
            game_log.append(f"--- Phase: {current_phase.name} ---")
        else:
            game_log.append("--- Round Over: Role Selection ---")
        last_phase = current_phase

def serialize_state(env):
    """Convert the PettingZoo environment state to a JSON-serializable dictionary."""
    global chosen_roles
    game = env.game
    
    # If roles_in_play is empty, it means the round just started/reset, so clear roles
    if not game.roles_in_play:
        chosen_roles.clear()
        
    # Global state details
    state = {
        "current_agent": env.agent_selection,
        "current_agent_idx": env.agent_name_mapping[env.agent_selection] if env.agent_selection in env.agent_name_mapping else -1,
        "round_number": game.round_number,
        "current_phase": game.current_phase.name if game.current_phase is not None else "INIT/ROLE_SELECT",
        "active_role": game.active_role.name if game.active_role is not None else None,
        "active_role_player": game.active_role_player,
        "governor_idx": game.governor_idx,
        "vp_chips": game.vp_chips,
        "colonists_supply": game.colonists_supply,
        "colonists_ship": game.colonists_ship,
        "quarry_stack": game.quarry_stack,
        "trading_house": [g.name for g in game.trading_house],
        "face_up_plantations": [t.name for t in game.face_up_plantations],
        "available_roles": [r.name for r in game.available_roles],
        "role_doubloons": {r.name: game.role_doubloons[r] for r in game.role_doubloons},
        "roles_in_play": [r.name for r in game.roles_in_play],
        "cargo_ships": [
            {
                "capacity": s.capacity,
                "current_load": s.current_load,
                "good_type": s.good_type.name if s.good_type is not None else None
            } for s in game.cargo_ships
        ],
        "building_supply": {b.name: count for b, count in game.building_supply.items()},
        "game_over": game.check_game_end(),
        "game_log": game_log,
        "players": []
    }
    
    # Populate player status
    scores = game.get_scores() if state["game_over"] else None
    
    for i, p in enumerate(game.players):
        # Build individual player dictionary
        p_state = {
            "index": p.player_idx,
            "type": player_types[i] if i < len(player_types) else "human",
            "doubloons": p.doubloons,
            "vp_chips": p.vp_chips,
            "unplaced_colonists": p.unplaced_colonists,
            "island_board": [
                {
                    "tile_type": t.tile_type.name,
                    "is_occupied": t.is_occupied
                } for t in p.island_board
            ],
            "city_board": [
                {
                    "building_type": b.building_type.name,
                    "colonists": b.colonists,
                    "capacity": BUILDING_DATA[b.building_type][2] if b.building_type in BUILDING_DATA else 0
                } for b in p.city_board
            ],
            "goods": {g.name: count for g, count in p.goods.items()},
            "goods_produced": p.goods_produced,
            "doubloons_earned": p.doubloons_earned,
            "empty_island_spaces": p.empty_island_spaces,
            "empty_city_spaces": p.empty_city_spaces,
        }
        
        if scores:
            total_vp, tie_breaker, shipping_vp, building_vp, bonus_vp = scores[i]
            p_state["scores"] = {
                "total_vp": total_vp,
                "tie_breaker": tie_breaker,
                "shipping_vp": shipping_vp,
                "building_vp": building_vp,
                "bonus_vp": bonus_vp
            }
        state["players"].append(p_state)
        
    # Valid actions for active player
    if state["game_over"]:
        state["valid_actions"] = []
    else:
        obs = env.observe(env.agent_selection)
        mask = obs["action_mask"]
        state["valid_actions"] = [int(idx) for idx, val in enumerate(mask) if val == 1]
        
    return state

@app.route('/')
def serve_index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/init', methods=['POST'])
def init_game():
    global game_env, player_types, game_log, undo_stack, last_phase, chosen_roles
    
    data = request.json or {}
    num_players = int(data.get("num_players", 3))
    raw_players = data.get("players", [])
    
    # Process types
    player_types = []
    for i in range(num_players):
        if i < len(raw_players):
            player_types.append(raw_players[i])
        else:
            player_types.append("human" if i == 0 else "ai_random")
            
    game_env = PuertoRicoEnv(num_players=num_players)
    game_env.reset()
    
    last_phase = game_env.game.current_phase
    game_log = [
        "--- Game Started ---",
        f"Initial Setup: {num_players} players.",
        "Indigo and Corn plantations dealt to players."
    ]
    
    if last_phase is not None:
        game_log.append(f"--- Phase: {last_phase.name} ---")
    else:
        game_log.append("--- Round 1: Role Selection ---")
        
    undo_stack = []
    chosen_roles = {}
    
    return jsonify(serialize_state(game_env))

@app.route('/api/state', methods=['GET'])
def get_state():
    if game_env is None:
        return jsonify({"error": "Game not initialized"}), 400
    return jsonify(serialize_state(game_env))

@app.route('/api/action', methods=['POST'])
def apply_action():
    global game_env, game_log, undo_stack, chosen_roles
    
    if game_env is None:
        return jsonify({"error": "Game not initialized"}), 400
        
    data = request.json or {}
    action_idx = data.get("action")
    
    if action_idx is None:
        return jsonify({"error": "Action parameter is missing"}), 400
        
    action_idx = int(action_idx)
    
    # Double check it is human's turn
    active_agent = game_env.agent_selection
    active_idx = game_env.agent_name_mapping[active_agent]
    active_type = player_types[active_idx]
    
    if active_type != "human":
        return jsonify({"error": "It is not the human player's turn"}), 400
        
    # Check if action is valid
    obs = game_env.observe(active_agent)
    if obs["action_mask"][action_idx] == 0:
        return jsonify({"error": f"Invalid action {action_idx} for active player."}), 400
        
    # Save UNDO snapshot BEFORE applying the human's action
    # Deep copy the env and keep a copy of the logs and chosen roles
    undo_stack.append((copy.deepcopy(game_env), list(game_log), dict(chosen_roles)))
    
    # Log and execute action
    action_text = get_action_description(active_idx, action_idx, game_env)
    game_log.append(action_text)
    
    if 0 <= action_idx <= 7:
        chosen_roles[Role(action_idx).name] = active_idx
        
    try:
        game_env.step(action_idx)
    except Exception as e:
        # If execution fails, restore state and raise error
        game_env, game_log, chosen_roles = undo_stack.pop()
        return jsonify({"error": f"Game engine error: {str(e)}"}), 500
        
    # Check phase transition after step
    check_phase_transition(game_env)
    
    return jsonify(serialize_state(game_env))

@app.route('/api/ai_step', methods=['POST'])
def ai_step():
    global game_env, game_log, chosen_roles
    
    if game_env is None:
        return jsonify({"error": "Game not initialized"}), 400
        
    if game_env.game.check_game_end():
        return jsonify({"error": "Game is already over"}), 400
        
    active_agent = game_env.agent_selection
    active_idx = game_env.agent_name_mapping[active_agent]
    active_type = player_types[active_idx]
    
    if active_type == "human":
        return jsonify({"error": "Cannot trigger AI step on a human player's turn"}), 400
        
    # Query corresponding Bot
    bot = BOT_MODELS.get(active_type)
    if bot is None:
        # Fallback to random if type mismatch
        bot = BOT_MODELS["ai_random"]
        
    obs = game_env.observe(active_agent)
    flat_obs = flatten_dict_observation(
        obs["observation"],
        game_env.observation_space("player_0")["observation"]
    )
    mask = obs["action_mask"]
    
    obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
    mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
    
    if hasattr(bot, "set_env"):
        bot.set_env(game_env)
        
    with torch.no_grad():
        if isinstance(bot, (ShippingRushAgent, FactoryRuleBasedAgent)):
            act, _, _, _ = bot.get_action_and_value(
                obs_t, mask_t,
                obs_dict=obs["observation"], player_idx=active_idx
            )
        else:
            act, _, _, _ = bot.get_action_and_value(obs_t, mask_t)
            
    chosen_action = int(act.item())
    
    # Apply selected action
    action_text = get_action_description(active_idx, chosen_action, game_env)
    # Prefix AI actions to distinguish them
    game_log.append(f"[AI] {action_text}")
    
    if 0 <= chosen_action <= 7:
        chosen_roles[Role(chosen_action).name] = active_idx
        
    try:
        game_env.step(chosen_action)
    except Exception as e:
        return jsonify({"error": f"Game engine error during AI step: {str(e)}"}), 500
        
    check_phase_transition(game_env)
    
    return jsonify(serialize_state(game_env))

@app.route('/api/undo', methods=['POST'])
def undo_turn():
    global game_env, game_log, undo_stack, chosen_roles
    
    if not undo_stack:
        return jsonify({"error": "No actions to undo"}), 400
        
    # Restore the last saved human-turn state
    game_env, game_log, chosen_roles = undo_stack.pop()
    
    global last_phase
    last_phase = game_env.game.current_phase
    
    return jsonify(serialize_state(game_env))

if __name__ == '__main__':
    # Ensure static directory exists
    os.makedirs(os.path.join(os.path.dirname(__file__), 'static'), exist_ok=True)
    print("Puerto Rico Web Game server started.")
    print("Navigate to http://127.0.0.1:5000 in your browser.")
    app.run(host='127.0.0.1', port=5000, debug=False)
