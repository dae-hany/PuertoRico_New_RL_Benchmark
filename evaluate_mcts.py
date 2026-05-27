"""
evaluate_mcts.py — MCTS agent evaluation for Puerto Rico benchmark.

Experiment A — MCTS vs Random (baseline check)
  Player 0: MCTSAgent   Players 1,2: RandomBot
  Purpose : verify MCTS learns to play better than chance

Experiment B — Simulation budget scaling sweep
  For each num_simulations value in --sim_budgets, run --games_per_config games.
  Purpose : characterise compute–performance tradeoff for the paper.

Usage (quick session runs):
  python evaluate_mcts.py --exp a \\
      --n_games 50 --num_simulations 50 --max_rollout_depth 50

  python evaluate_mcts.py --exp b \\
      --games_per_config 20 --sim_budgets 50 100 200 --max_rollout_depth 50

Usage (paper-quality, offline):
  python evaluate_mcts.py --exp a \\
      --n_games 200 --num_simulations 200 --max_rollout_depth 100

  python evaluate_mcts.py --exp b \\
      --games_per_config 100 --sim_budgets 50 100 200 500 --max_rollout_depth 100

Timing reference (per MCTS decision, 3.1 GHz):
  sims= 50, depth= 50 → ~0.47 s/move
  sims=100, depth= 50 → ~0.91 s/move
  sims=200, depth= 50 → ~1.74 s/move
  sims=200, depth=100 → ~3.10 s/move  (meets 5 s paper budget)
  Per game ≈ 107 MCTS decisions.
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.mcts_agent import MCTSAgent
from agents.heuristic_bots import RandomBot

N_PLAYERS = 3
OBS_DIM   = 293
ACT_DIM   = 200


# ── Wilson 95% CI ──────────────────────────────────────────────────────────────

def wilson_ci(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p      = wins / n
    denom  = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


# ── Environment factory ────────────────────────────────────────────────────────

def make_env(seed=None):
    env = PuertoRicoEnv(num_players=N_PLAYERS, random_seed_mode=(seed is not None),
                        fixed_seed=seed if seed is not None else 42)
    return CleanRLAECWrapper(env)


# ── Single episode ─────────────────────────────────────────────────────────────

def run_episode(agents: list, seed: int, device: str) -> dict:
    """
    Run one complete game.  agents[0] = MCTS, agents[1..] = opponents.
    Returns stats dict: winner, vps, ep_steps, mcts_move_times.
    """
    env = make_env(seed)
    env.reset()
    ep_steps     = 0
    mcts_times   = []

    while env.agents:
        ag   = env.agent_selection
        term = env.terminations.get(ag, False)
        trunc= env.truncations.get(ag, False)
        if term or trunc:
            env.step(None)
            continue

        obs    = env.observe(ag)
        obs_t  = torch.FloatTensor(obs["observation"]).unsqueeze(0).to(device)
        mask_t = torch.FloatTensor(obs["action_mask"]).unsqueeze(0).to(device)
        p_idx  = env.unwrapped.agent_name_mapping[ag]
        agent  = agents[p_idx]

        if hasattr(agent, "set_env"):
            agent.set_env(env.unwrapped)

        t0 = time.perf_counter() if p_idx == 0 else None
        with torch.no_grad():
            a, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
        if t0 is not None:
            mcts_times.append(time.perf_counter() - t0)

        env.step(int(a.item()))
        ep_steps += 1

    base    = env.unwrapped
    scores  = base.game.get_scores()
    best_vp = max(s[0] for s in scores)
    best_tb = max(s[1] for s in scores if s[0] == best_vp)
    winners = [i for i, s in enumerate(scores)
               if s[0] == best_vp and s[1] == best_tb]

    return {
        "winner":      winners[0] if len(winners) == 1 else -1,
        "winners":     winners,
        "total_vp":    [s[0] for s in scores],
        "ep_steps":    ep_steps,
        "mcts_times":  mcts_times,
    }


# ── Experiment runner ──────────────────────────────────────────────────────────

def run_matchup(agents: list, n_games: int, label: str,
                device: str, seed_offset: int = 0) -> dict:
    """Run n_games and return aggregated statistics + per-game raw data."""
    wins    = [0] * N_PLAYERS
    vps     = [[] for _ in range(N_PLAYERS)]
    ep_lens = []
    all_mcts_times = []
    raw_games = []

    t0 = time.time()
    for g in range(n_games):
        seed  = g + seed_offset
        stats = run_episode(agents, seed, device)

        for w in stats["winners"]:
            wins[w] += 1.0 / len(stats["winners"])
        for i, vp in enumerate(stats["total_vp"]):
            vps[i].append(vp)
        ep_lens.append(stats["ep_steps"])
        all_mcts_times.extend(stats["mcts_times"])
        raw_games.append({
            "game_idx": g,
            "winner":   stats["winner"],
            "vps":      stats["total_vp"],
            "ep_steps": stats["ep_steps"],
            "avg_mcts_time": float(np.mean(stats["mcts_times"])) if stats["mcts_times"] else 0.0,
        })

        elapsed = time.time() - t0
        rate    = (g + 1) / elapsed
        eta     = (n_games - g - 1) / rate if rate > 0 else 0
        print(f"  [{label}] game {g+1:>4}/{n_games} | "
              f"wins_p0={wins[0]:.0f} | "
              f"vp={stats['total_vp'][0]:>2} | "
              f"steps={stats['ep_steps']:>4} | "
              f"mcts={np.mean(stats['mcts_times']):.2f}s | "
              f"ETA {eta/60:.1f}m", flush=True)

    elapsed = time.time() - t0
    win_rates = [w / n_games for w in wins]
    ci        = [wilson_ci(int(round(w)), n_games) for w in wins]

    result = {
        "label":       label,
        "n_games":     n_games,
        "win_rates":   win_rates,
        "win_ci_95":   ci,
        "mean_vp":     [float(np.mean(v)) for v in vps],
        "std_vp":      [float(np.std(v))  for v in vps],
        "mean_ep_len": float(np.mean(ep_lens)),
        "std_ep_len":  float(np.std(ep_lens)),
        "mean_mcts_time_s": float(np.mean(all_mcts_times)) if all_mcts_times else 0.0,
        "elapsed_s":   round(elapsed, 1),
        "raw_games":   raw_games,
    }
    return result


def print_result(result: dict):
    label    = result["label"]
    wr       = result["win_rates"]
    ci       = result["win_ci_95"]
    mvp      = result["mean_vp"]
    svp      = result["std_vp"]
    print(f"\n  {label} — {result['n_games']} games, {result['elapsed_s']:.0f}s")
    print(f"  Win rates (95% CI):")
    for i, role in enumerate(["MCTS", "Random-1", "Random-2"]):
        lo, hi = ci[i]
        margin = (hi - lo) / 2
        print(f"    {role:<12}: {wr[i]:.3f} ± {margin:.3f}  [{lo:.3f}, {hi:.3f}]")
    print(f"  Mean VP: MCTS={mvp[0]:.1f}±{svp[0]:.1f}  "
          f"Rand1={mvp[1]:.1f}±{svp[1]:.1f}  Rand2={mvp[2]:.1f}±{svp[2]:.1f}")
    print(f"  Mean game length: {result['mean_ep_len']:.1f} ± {result['std_ep_len']:.1f} steps")
    print(f"  Mean MCTS time/move: {result['mean_mcts_time_s']:.3f}s")
    print(f"  Sum of win rates: {sum(wr):.3f}")


def save_result(result: dict, out_dir: str, filename: str):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, filename + ".json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved → {json_path}")

    csv_path = os.path.join(out_dir, filename + ".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game_idx", "winner", "vp_mcts", "vp_rand1", "vp_rand2",
                    "ep_steps", "avg_mcts_time_s"])
        for g in result["raw_games"]:
            w.writerow([g["game_idx"], g["winner"],
                        g["vps"][0], g["vps"][1], g["vps"][2],
                        g["ep_steps"], f"{g['avg_mcts_time']:.3f}"])
    print(f"  Saved → {csv_path}")


# ── Experiment A ──────────────────────────────────────────────────────────────

def exp_a(args, device: str):
    """MCTS vs 2 Random agents."""
    print(f"\n{'='*60}")
    print(f"  Experiment A: MCTS vs Random × 2")
    print(f"  num_simulations={args.num_simulations}, "
          f"max_rollout_depth={args.max_rollout_depth}, "
          f"n_games={args.n_games}")
    print(f"  Expected runtime: ~{args.num_simulations/200 * (args.max_rollout_depth or 520)/100 * 3.1 * 107 * args.n_games / 3600:.1f} h")
    print(f"{'='*60}")

    agents = [
        MCTSAgent(num_simulations=args.num_simulations,
                  max_rollout_depth=args.max_rollout_depth,
                  c_uct=args.c_uct, seed=args.seed),
        RandomBot(),
        RandomBot(),
    ]
    result = run_matchup(agents, args.n_games,
                         label=f"MCTS(sims={args.num_simulations},depth={args.max_rollout_depth})-vs-Random",
                         device=device, seed_offset=args.seed)
    print_result(result)
    fname = f"exp_a_sims{args.num_simulations}_depth{args.max_rollout_depth}_games{args.n_games}"
    save_result(result, args.out_dir, fname)

    # Summary CSV row
    summary_csv = os.path.join(args.out_dir, "exp_a_summary.csv")
    write_header = not os.path.exists(summary_csv)
    with open(summary_csv, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["n_games", "num_simulations", "max_rollout_depth",
                        "mcts_win_rate", "mcts_win_lo", "mcts_win_hi",
                        "mcts_mean_vp", "mcts_std_vp",
                        "mean_ep_len", "mean_mcts_time_s"])
        lo, hi = result["win_ci_95"][0]
        w.writerow([args.n_games, args.num_simulations, args.max_rollout_depth,
                    round(result["win_rates"][0], 4),
                    round(lo, 4), round(hi, 4),
                    round(result["mean_vp"][0], 2),
                    round(result["std_vp"][0], 2),
                    round(result["mean_ep_len"], 1),
                    round(result["mean_mcts_time_s"], 3)])
    print(f"  Summary appended → {summary_csv}")


# ── Experiment B ──────────────────────────────────────────────────────────────

def exp_b(args, device: str):
    """Simulation budget scaling sweep."""
    print(f"\n{'='*60}")
    print(f"  Experiment B: Simulation budget sweep")
    print(f"  sim_budgets={args.sim_budgets}, "
          f"max_rollout_depth={args.max_rollout_depth}, "
          f"games_per_config={args.games_per_config}")
    print(f"{'='*60}")

    summary_rows = []

    for n_sims in args.sim_budgets:
        print(f"\n  --- num_simulations={n_sims} ---")
        agents = [
            MCTSAgent(num_simulations=n_sims,
                      max_rollout_depth=args.max_rollout_depth,
                      c_uct=args.c_uct, seed=args.seed),
            RandomBot(),
            RandomBot(),
        ]
        result = run_matchup(agents, args.games_per_config,
                             label=f"MCTS(sims={n_sims})-vs-Random",
                             device=device, seed_offset=args.seed)
        print_result(result)
        fname = f"exp_b_sims{n_sims}_depth{args.max_rollout_depth}_games{args.games_per_config}"
        save_result(result, args.out_dir, fname)

        lo, hi = result["win_ci_95"][0]
        summary_rows.append({
            "num_simulations": n_sims,
            "max_rollout_depth": args.max_rollout_depth,
            "games_per_config": args.games_per_config,
            "win_rate":   round(result["win_rates"][0], 4),
            "win_lo":     round(lo, 4),
            "win_hi":     round(hi, 4),
            "mean_vp":    round(result["mean_vp"][0], 2),
            "std_vp":     round(result["std_vp"][0], 2),
            "mean_ep_len": round(result["mean_ep_len"], 1),
            "mean_mcts_time_s": round(result["mean_mcts_time_s"], 3),
        })

    # Save combined summary
    summary_path = os.path.join(args.out_dir, "exp_b_scaling_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(summary_rows[0].keys()))
        for row in summary_rows:
            w.writerow(list(row.values()))
    print(f"\n  Scaling summary → {summary_path}")

    json_path = os.path.join(args.out_dir, "exp_b_scaling_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"  Scaling summary → {json_path}")

    # Print table
    print(f"\n  Simulation budget vs win rate (MCTS player_0):")
    print(f"  {'sims':>6}  {'win_rate':>10}  {'95% CI':>22}  {'mean_vp':>8}  {'time/move':>10}")
    for row in summary_rows:
        print(f"  {row['num_simulations']:>6}  {row['win_rate']:>10.3f}  "
              f"[{row['win_lo']:.3f}, {row['win_hi']:.3f}]  "
              f"{row['mean_vp']:>8.1f}  {row['mean_mcts_time_s']:>8.3f}s")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="MCTS Evaluation — Puerto Rico")
    p.add_argument("--exp", choices=["a", "b", "ab"], default="a",
                   help="Which experiment(s) to run: a, b, or ab")

    # Experiment A
    p.add_argument("--n_games",          type=int,   default=50,
                   help="[Exp A] Number of games to play")
    p.add_argument("--num_simulations",  type=int,   default=200,
                   help="[Exp A/B] MCTS simulations per move")

    # Experiment B
    p.add_argument("--games_per_config", type=int,   default=20,
                   help="[Exp B] Games per simulation budget")
    p.add_argument("--sim_budgets",      type=int,   nargs="+",
                   default=[50, 100, 200, 500],
                   help="[Exp B] Simulation budgets to sweep")

    # Shared MCTS config
    p.add_argument("--max_rollout_depth", type=int,  default=None,
                   help="Max rollout steps (None=full game). Use 50-100 for speed.")
    p.add_argument("--c_uct",            type=float, default=1.414)
    p.add_argument("--seed",             type=int,   default=42)

    p.add_argument("--out_dir", type=str, default="results/mcts_eval")
    p.add_argument("--device",  type=str, default="cpu",
                   help="Device for non-MCTS agents (cpu recommended)")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device
    print(f"Device: {device}")
    print(f"Output: {args.out_dir}")

    if args.exp in ("a", "ab"):
        exp_a(args, device)
    if args.exp in ("b", "ab"):
        exp_b(args, device)


if __name__ == "__main__":
    main()
