"""
Evaluation Script: Trained Agent (PPO or DQN) vs 2 Random Opponents.

Each agent is evaluated at all 3 starting positions (seats), 500 games each.
Greedy action selection is used (no exploration noise).

Usage:
  python baselines/evaluate_vs_random.py \\
      --ppo-checkpoint report/benchmark/ppo_mp_baseline_1_1778504414/agent.pt \\
      --dqn-checkpoint report/benchmark/dqn_mp_baseline_1_1778504400/agent.pt \\
      --n-games 500
"""

import argparse
import os
import sys
import random
import json
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.action_value_agent import ActionValueAgent
from baselines.run_planning import MCTSAgent

NUM_PLAYERS = 3


# ─────────────────────────────────────────────────────────────
# Network definitions — must match training scripts exactly.
# ─────────────────────────────────────────────────────────────

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class PPOAgent(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, 256)),
            nn.ReLU(),
        )
        self.actor = layer_init(nn.Linear(256, action_dim), std=0.01)
        self.critic = layer_init(nn.Linear(256, 1), std=1)

    def get_action(self, x, mask):
        """Greedy (argmax) action selection for evaluation."""
        logits = self.actor(self.network(x)) + (mask - 1.0) * 1e8
        return torch.argmax(logits, dim=1)


class DQNAgent(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, x, mask):
        return self.network(x) + (mask - 1.0) * 1e8


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def load_agent(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    obs_dim = checkpoint["obs_dim"]
    action_dim = checkpoint["action_dim"]
    exp_name = checkpoint["args"].get("exp_name", "")

    if "ppo" in exp_name:
        agent = PPOAgent(obs_dim, action_dim)
        algo = "PPO"
    else:
        agent = DQNAgent(obs_dim, action_dim)
        algo = "DQN"

    agent.load_state_dict(checkpoint["model_state_dict"])
    agent.eval()
    agent.to(device)
    return agent, algo, obs_dim, action_dim


def select_trained_action(agent, algo, flat_obs, mask, device):
    obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0).to(device)
    mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        if algo == "PPO":
            return agent.get_action(obs_t, mask_t).item()
        else:
            return torch.argmax(agent(obs_t, mask_t), dim=1).item()


def select_random_action(mask):
    valid = np.where(mask == 1)[0]
    return int(random.choice(valid)) if len(valid) > 0 else 15


def run_games(agent_or_path, algo, trained_seat, n_games, device):
    """
    Run n_games with the trained agent fixed at `trained_seat`.
    The other 2 seats play randomly.
    Returns per-seat statistics dict.
    """
    wins = draws = losses = 0
    vp_records = []
    trained_name = f"player_{trained_seat}"

    for game_idx in range(n_games):
        base_env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
        env = CleanRLAECWrapper(base_env)
        
        if algo == "ActionValueAgent":
            agent_or_path.set_env(base_env)
            
        env.reset()

        episode_metrics = None

        for agent_name in env.agent_iter():
            obs, reward, termination, truncation, info = env.last()

            if termination or truncation:
                # Capture metrics from the first agent that has them
                if episode_metrics is None and "episode_metrics" in info:
                    episode_metrics = info["episode_metrics"]
                env.step(None)
                continue

            p_idx = int(agent_name.split("_")[1])
            flat_obs = obs["observation"]
            mask = obs["action_mask"]

            if p_idx == trained_seat:
                if algo in ["PPO", "DQN"]:
                    action = select_trained_action(agent_or_path, algo, flat_obs, mask, device)
                elif algo == "ActionValueAgent":
                    # ActionValueAgent has get_action_and_value
                    obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
                    mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
                    action_t, _, _, _ = agent_or_path.get_action_and_value(obs_t, mask_t)
                    action = int(action_t.item())
                elif algo == "MCTSAgent":
                    # MCTSAgent needs state
                    action = agent_or_path.search(env.unwrapped)
            else:
                action = select_random_action(mask)

            env.step(action)

        # Determine outcome from episode_metrics
        if episode_metrics and "player_stats" in episode_metrics:
            player_stats = episode_metrics["player_stats"]
            trained_vp = player_stats.get(trained_name, {}).get("total_vp", 0)
            others_max_vp = max(
                s.get("total_vp", 0) for k, s in player_stats.items() if k != trained_name
            )
            vp_records.append(trained_vp)

            if trained_vp > others_max_vp:
                wins += 1
            elif trained_vp == others_max_vp:
                draws += 1
            else:
                losses += 1
        else:
            # Invalid-action error terminated the game; count as loss
            losses += 1
            vp_records.append(0)

        if (game_idx + 1) % 100 == 0:
            wr = wins / (game_idx + 1)
            print(f"  Seat {trained_seat}: {game_idx + 1}/{n_games} | "
                  f"W/D/L: {wins}/{draws}/{losses} | WR: {wr:.3f}")

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / n_games,
        "avg_vp": float(np.mean(vp_records)) if vp_records else 0.0,
        "std_vp": float(np.std(vp_records)) if vp_records else 0.0,
    }


# ─────────────────────────────────────────────────────────────
# Per-checkpoint evaluation
# ─────────────────────────────────────────────────────────────

def evaluate(checkpoint_path, algo, n_games_per_seat, device):
    if algo in ["PPO", "DQN"]:
        agent, loaded_algo, obs_dim, action_dim = load_agent(checkpoint_path, device)
        algo = loaded_algo
    elif algo == "ActionValueAgent":
        agent = ActionValueAgent()
        obs_dim = action_dim = "N/A"
    elif algo == "MCTSAgent":
        agent = MCTSAgent(num_players=NUM_PLAYERS, simulations=30, ucb_c=1.4)
        obs_dim = action_dim = "N/A"
    else:
        raise ValueError(f"Unknown algo: {algo}")

    print(f"\n{'='*60}")
    print(f"Algorithm : {algo}")
    print(f"Checkpoint: {checkpoint_path if checkpoint_path else 'None (Heuristic/Search)'}")
    print(f"obs_dim={obs_dim}, action_dim={action_dim}, device={device}")
    print(f"Games per seat: {n_games_per_seat}  (Total: {n_games_per_seat * NUM_PLAYERS})")
    print(f"{'='*60}")

    seat_results = {}
    for seat in range(NUM_PLAYERS):
        print(f"\n[Seat {seat}] Running {n_games_per_seat} games ...")
        result = run_games(agent, algo, seat, n_games_per_seat, device)
        seat_results[f"seat_{seat}"] = result
        print(f"  → Win Rate: {result['win_rate']:.3f} | "
              f"Avg VP: {result['avg_vp']:.2f} ± {result['std_vp']:.2f}")

    total_wins = sum(r["wins"] for r in seat_results.values())
    total_draws = sum(r["draws"] for r in seat_results.values())
    total_games = n_games_per_seat * NUM_PLAYERS
    overall_wr = total_wins / total_games

    print(f"\n{'='*60}")
    print(f"[{algo}] Overall  Win Rate : {overall_wr:.3f}  ({total_wins}/{total_games})")
    print(f"[{algo}] Overall Draw Rate : {total_draws / total_games:.3f}")
    print(f"{'='*60}")

    return algo, {
        **seat_results,
        "overall": {
            "total_games": total_games,
            "wins": total_wins,
            "draws": total_draws,
            "win_rate": overall_wr,
        },
    }


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained PPO/DQN agent(s) against 2 random opponents."
    )
    parser.add_argument("--ppo-checkpoint", type=str, default=None,
                        help="Path to PPO agent.pt")
    parser.add_argument("--dqn-checkpoint", type=str, default=None,
                        help="Path to DQN agent.pt")
    parser.add_argument("--n-games", type=int, default=500,
                        help="Games per starting seat (total = n_games × 3)")
    parser.add_argument("--output-dir", type=str, default="report/benchmark",
                        help="Directory to save the JSON result file")
    args = parser.parse_args()

    parser.add_argument("--include-ava", action="store_true",
                        help="Include ActionValueAgent in evaluation")
    parser.add_argument("--include-mcts", action="store_true",
                        help="Include MCTSAgent in evaluation")
    args = parser.parse_args()

    eval_targets = []
    if args.ppo_checkpoint:
        eval_targets.append(("PPO", args.ppo_checkpoint))
    if args.dqn_checkpoint:
        eval_targets.append(("DQN", args.dqn_checkpoint))
    if args.include_ava:
        eval_targets.append(("ActionValueAgent", None))
    if args.include_mcts:
        eval_targets.append(("MCTSAgent", None))
        
    if not eval_targets:
        parser.error("Provide at least one of --ppo-checkpoint, --dqn-checkpoint, --include-ava, or --include-mcts.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = {}
    t0 = time.time()

    for algo, path in eval_targets:
        evaluated_algo, results = evaluate(path, algo, args.n_games, device)
        all_results[evaluated_algo] = results

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"eval_vs_random_{int(time.time())}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=4)

    print(f"\nResults saved → {out_path}")
    print(f"Total evaluation time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
