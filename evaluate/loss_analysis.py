"""
Batch game runner: PPO vs ActionValueBot — identifies losing games for replay analysis.
Runs N games, records win/loss with seed, and captures key statistics for losses.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import random
import json
from collections import defaultdict

from env.pr_env import PuertoRicoEnv
from utils.env_wrappers import flatten_dict_observation, get_flattened_obs_dim
from agents.ppo_agent import PPOAgent
from agents.action_value_agent import ActionValueAgent
from agents.heuristic_bots import RandomBot
from configs.constants import Good, BuildingType, BUILDING_DATA, Role


MODEL_PATH = "models/ppo_checkpoints/winner_takes_all_stochastic_heuristic_bot/PPO_PR_Server_winner_takes_all_stochastic_heuristic_bot_20260416_103319_step_496435200.pth"
NUM_GAMES = 50
PPO_SEAT = 0
BOT_TYPE = "actionvalue"  # The strongest heuristic bot


def load_ppo(path, obs_dim, action_dim):
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    max_idx = -1
    for k in state_dict:
        if k.startswith("shared_trunk."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                max_idx = max(max_idx, int(parts[1]))
    num_res = max_idx + 1 if max_idx != -1 else 3
    agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, num_res_blocks=num_res)
    agent.load_state_dict(state_dict)
    agent.eval()
    return agent


def get_action(agent, obs, obs_space, is_ppo=True, env=None, player_idx=0):
    flat = flatten_dict_observation(obs["observation"], obs_space)
    mask = obs["action_mask"]
    obs_t = torch.as_tensor(flat, dtype=torch.float32).unsqueeze(0)
    mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        if is_ppo:
            act, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
        elif isinstance(agent, ActionValueAgent):
            act, _, _, _ = agent.get_action_and_value(
                obs_t, mask_t, obs_dict=obs["observation"], player_idx=player_idx
            )
        else:
            act, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
    return int(act.item())


def extract_game_state(env):
    """Extract detailed game end state for analysis."""
    game = env.game
    scores = game.get_scores()
    
    player_details = []
    for i in range(3):
        p = game.players[i]
        
        # VP decomposition
        building_vp = 0
        large_bonus_vp = 0
        buildings_owned = []
        for b in p.city_board:
            bt = b.building_type
            if bt not in (BuildingType.EMPTY, BuildingType.OCCUPIED_SPACE):
                building_vp += BUILDING_DATA[bt][1]
                buildings_owned.append(bt.name)
                
        shipping_vp = p.vp_chips
        
        # Production capacity
        prod = {}
        for g in Good:
            prod[g.name] = p.goods[g]
        
        # Island board summary
        island_tiles = defaultdict(int)
        occupied_tiles = defaultdict(int)
        for t in p.island_board:
            if t.tile_type.name != "EMPTY":
                island_tiles[t.tile_type.name] += 1
                if t.is_occupied:
                    occupied_tiles[t.tile_type.name] += 1
        
        player_details.append({
            "total_score": scores[i][0],
            "tiebreaker": scores[i][1],
            "shipping_vp": shipping_vp,
            "building_vp": building_vp,
            "doubloons": p.doubloons,
            "buildings": buildings_owned,
            "goods": dict(prod),
            "island_tiles": dict(island_tiles),
            "occupied_tiles": dict(occupied_tiles),
            "empty_city": p.empty_city_spaces,
            "empty_island": p.empty_island_spaces,
        })
    
    # Game end reason
    end_reason = "unknown"
    if game.vp_chips <= 0:
        end_reason = "vp_depleted"
    elif any(p.empty_city_spaces == 0 for p in game.players):
        end_reason = "city_filled"
    elif getattr(game, '_colonists_ship_underfilled', False):
        end_reason = "colonists_depleted"
    
    return {
        "scores": [(s[0], s[1]) for s in scores],
        "end_reason": end_reason,
        "players": player_details,
    }


def run_batch():
    env = PuertoRicoEnv(num_players=3, max_game_steps=1500)
    obs_space = env.observation_space("player_0")["observation"]
    obs_dim = get_flattened_obs_dim(obs_space)
    action_dim = env.action_space("player_0").n

    print(f"Loading PPO model from {os.path.basename(MODEL_PATH)}...")
    ppo = load_ppo(MODEL_PATH, obs_dim, action_dim)

    bot1 = ActionValueAgent(action_dim).eval()
    bot2 = ActionValueAgent(action_dim).eval()
    bot1.set_env(env)
    bot2.set_env(env)

    results = []
    losses = []
    wins = 0
    role_counts = defaultdict(lambda: defaultdict(int))

    for game_idx in range(NUM_GAMES):
        seed = game_idx + 1
        random.seed(seed)
        np.random.seed(seed)
        env.reset(seed=seed)
        bot1.set_env(env)
        bot2.set_env(env)

        agents_map = {
            0: (ppo, True, "PPO"),
            1: (bot1, False, "ActionValueBot_1"),
            2: (bot2, False, "ActionValueBot_2"),
        }

        step = 0
        role_tracker = defaultdict(list)
        
        while True:
            agent_name = env.agent_selection
            obs, reward, term, trunc, info = env.last()

            if term or trunc:
                if "error" in info:
                    print(f"  Game {game_idx+1} (seed={seed}): ERROR - {info['error']}")
                break

            p_idx = int(agent_name.split("_")[1])
            agent_obj, is_ppo, label = agents_map[p_idx]
            
            action = get_action(agent_obj, obs, obs_space, is_ppo=is_ppo, env=env, player_idx=p_idx)
            
            # Track role selections
            if 0 <= action <= 7:
                role_tracker[p_idx].append(Role(action).name)
            
            env.step(action)
            step += 1
            if step > 5000:
                print(f"  Game {game_idx+1}: TIMEOUT")
                break

        state = extract_game_state(env)
        ppo_score = state["scores"][PPO_SEAT][0]
        max_opp = max(state["scores"][i][0] for i in range(3) if i != PPO_SEAT)
        ppo_won = ppo_score >= max_opp
        
        if ppo_won:
            wins += 1
            result_str = "WIN"
        else:
            result_str = "LOSS"
            losses.append({
                "seed": seed,
                "game_idx": game_idx + 1,
                "state": state,
                "roles": dict(role_tracker),
                "steps": step,
            })

        margin = ppo_score - max_opp
        print(f"  Game {game_idx+1:3d} (seed={seed:3d}): {result_str}  "
              f"PPO={ppo_score:2d}  Opp_best={max_opp:2d}  margin={margin:+3d}  "
              f"end={state['end_reason']}  steps={step}")

    # Summary
    print(f"\n{'='*70}")
    print(f"BATCH SUMMARY: {wins}/{NUM_GAMES} wins ({100*wins/NUM_GAMES:.1f}%)")
    print(f"Losses: {len(losses)} games")
    print(f"{'='*70}")

    if losses:
        print(f"\n{'='*70}")
        print("DETAILED LOSS ANALYSIS")
        print(f"{'='*70}")
        
        # Aggregate loss patterns
        loss_end_reasons = defaultdict(int)
        loss_vp_gaps = []
        ppo_building_vp_losses = []
        ppo_shipping_vp_losses = []
        opp_building_vp_wins = []
        opp_shipping_vp_wins = []
        ppo_buildings_in_losses = defaultdict(int)
        opp_buildings_in_losses = defaultdict(int)
        
        for loss in losses:
            st = loss["state"]
            loss_end_reasons[st["end_reason"]] += 1
            
            ppo_p = st["players"][PPO_SEAT]
            loss_vp_gaps.append(ppo_p["total_score"] - max(st["scores"][i][0] for i in range(3) if i != PPO_SEAT))
            ppo_building_vp_losses.append(ppo_p["building_vp"])
            ppo_shipping_vp_losses.append(ppo_p["shipping_vp"])
            
            for b in ppo_p["buildings"]:
                ppo_buildings_in_losses[b] += 1
            
            # Best opponent in this loss
            best_opp_idx = max([i for i in range(3) if i != PPO_SEAT], key=lambda i: st["scores"][i][0])
            opp_p = st["players"][best_opp_idx]
            opp_building_vp_wins.append(opp_p["building_vp"])
            opp_shipping_vp_wins.append(opp_p["shipping_vp"])
            for b in opp_p["buildings"]:
                opp_buildings_in_losses[b] += 1
        
        print(f"\n--- End Reasons in Losses ---")
        for reason, cnt in sorted(loss_end_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {cnt}")
        
        print(f"\n--- VP Gap (PPO - Best Opponent) ---")
        print(f"  Mean: {np.mean(loss_vp_gaps):.1f}")
        print(f"  Range: {min(loss_vp_gaps)} to {max(loss_vp_gaps)}")
        
        print(f"\n--- PPO VP Decomposition in Losses ---")
        print(f"  Shipping VP: {np.mean(ppo_shipping_vp_losses):.1f} (avg)")
        print(f"  Building VP: {np.mean(ppo_building_vp_losses):.1f} (avg)")
        
        print(f"\n--- Winning Opponent VP Decomposition ---")
        print(f"  Shipping VP: {np.mean(opp_shipping_vp_wins):.1f} (avg)")
        print(f"  Building VP: {np.mean(opp_building_vp_wins):.1f} (avg)")
        
        print(f"\n--- PPO Buildings in Losses (top 10) ---")
        for b, cnt in sorted(ppo_buildings_in_losses.items(), key=lambda x: -x[1])[:10]:
            print(f"  {b}: {cnt}/{len(losses)}")
        
        print(f"\n--- Winning Opp Buildings in Losses (top 10) ---")
        for b, cnt in sorted(opp_buildings_in_losses.items(), key=lambda x: -x[1])[:10]:
            print(f"  {b}: {cnt}/{len(losses)}")
        
        print(f"\n--- Individual Loss Details ---")
        for loss in losses:
            st = loss["state"]
            ppo_p = st["players"][PPO_SEAT]
            best_opp_idx = max([i for i in range(3) if i != PPO_SEAT], key=lambda i: st["scores"][i][0])
            opp_p = st["players"][best_opp_idx]
            print(f"\n  Seed {loss['seed']:3d} | PPO: {ppo_p['total_score']}VP (ship:{ppo_p['shipping_vp']} bld:{ppo_p['building_vp']}) "
                  f"| Opp[{best_opp_idx}]: {opp_p['total_score']}VP (ship:{opp_p['shipping_vp']} bld:{opp_p['building_vp']})")
            print(f"    End: {st['end_reason']} | Steps: {loss['steps']}")
            print(f"    PPO bldgs: {', '.join(ppo_p['buildings'][:8])}")
            print(f"    Opp bldgs: {', '.join(opp_p['buildings'][:8])}")
            ppo_roles = loss["roles"].get(PPO_SEAT, [])
            print(f"    PPO roles: {', '.join(ppo_roles)}")

    # Save full results to JSON
    output = {
        "model": os.path.basename(MODEL_PATH),
        "opponent": BOT_TYPE,
        "num_games": NUM_GAMES,
        "wins": wins,
        "win_rate": wins / NUM_GAMES,
        "losses": losses,
    }
    out_path = "logs/loss_analysis_batch.json"
    os.makedirs("logs", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    run_batch()
