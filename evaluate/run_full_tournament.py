"""
run_full_tournament.py — 7-Agent Full Tournament Evaluation

2-Tier 설계:
  Tier 1: Random, ActionValue, Shipping, TradeBuilding, PPO, DQN (6-way round-robin)
  Tier 2: MCTS + ActionValue + Shipping + Random (앵커 warm-start)

Usage
-----
venv/bin/python evaluate/run_full_tournament.py \\
    --ppo-path report/benchmark/.../agent.pt \\
    --dqn-path report/benchmark/.../agent.pt \\
    --games-per-perm 200 \\
    --mcts-simulations 200 \\
    --mcts-games 50 \\
    --workers 60 \\
    --report-tag paper_main

Dry-run (sanity check):
    --dry-run          # 각 perm당 1게임
    --skip-mcts        # Tier 2 생략
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import itertools
import json
import time

import torch
import torch.nn as nn
import torch.multiprocessing as mp
import numpy as np
import pandas as pd

from env.pr_env import PuertoRicoEnv
from agents.action_value_agent import ActionValueAgent
from agents.shipping_rush_agent import ShippingRushAgent
from agents.trade_building_agent import TradeBuildingAgent
from agents.heuristic_bots import RandomBot
from utils.evaluation.evaluator import GameEvaluator
from utils.evaluation.metrics import (
    TrueSkillTracker,
    VPMarginTracker,
    VPDecompositionTracker,
    RoleEntropyTracker,
)
from utils.evaluation.plotter import (
    save_trueskill_plot,
    save_vp_margin_boxplot,
    save_vp_decomposition_plot,
    save_role_selection_plot,
    save_winrate_plot,
    save_apa_ppa_correlation_plot,
    save_value_network_vs_heuristic_plot,
)

try:
    from evaluate.run_league import load_ppo, _accumulate
except ImportError:
    from agents.ppo_agent import PPOAgent

    def load_ppo(path: str, obs_dim: int, action_dim: int, label: str = "PPO"):
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"[{label}] Checkpoint not found: {path}")
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        max_idx = -1
        for k in state_dict.keys():
            if k.startswith("shared_trunk."):
                parts = k.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    max_idx = max(max_idx, int(parts[1]))
        num_res_blocks = max_idx + 1 if max_idx != -1 else 3
        print(f"  [{label}] PPOAgent (res:{num_res_blocks}) — {os.path.basename(path)}")
        agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, num_res_blocks=num_res_blocks)
        agent.load_state_dict(state_dict)
        agent.eval()
        return agent

    def _accumulate(raw_results, pool,
                    ts, vp_margin, vp_decomp, role_entropy,
                    win_counts, win_counts_focal,
                    games_played, games_played_focal,
                    total_apa_heu, total_ppa_heu,
                    total_apa_val, total_ppa_val,
                    focal_agents, all_value_pairs):
        for match in raw_results:
            ts.update(match["ranks"])
            vp_margin.update(match["scores"])
            vp_decomp.update(match["vp_decomp"])
            role_entropy.update(match["role_counts"])

            is_focal_game = any(n in focal_agents for n in match["ranks"])

            for name in match["ranks"]:
                if name not in pool:
                    continue
                games_played[name] += 1
                if is_focal_game:
                    games_played_focal[name] += 1
                if match["ranks"][name] == 1:
                    win_counts[name] += 1
                    if is_focal_game:
                        win_counts_focal[name] += 1

            for name, v in match["apa_heu"].items():
                if name in pool:
                    total_apa_heu[name] += v
            for name, v in match["ppa_heu"].items():
                if name in pool:
                    total_ppa_heu[name] += v
            for name, v in match["apa_val"].items():
                if name in pool:
                    total_apa_val[name] += v
            for name, v in match["ppa_val"].items():
                if name in pool:
                    total_ppa_val[name] += v

            all_value_pairs.extend(match.get("value_pairs", []))


NUM_PLAYERS = 3
ACTION_DIM  = 200


# ── Wrapper classes ────────────────────────────────────────────────────────────

class DQNAgent(nn.Module):
    """QNetwork-compatible wrapper for GameEvaluator dispatch (else branch)."""

    def __init__(self, obs_dim: int, action_dim: int = 200):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def get_action_and_value(self, obs_t, mask_t, action=None):
        masked_q = self.network(obs_t) + (mask_t - 1.0) * 1e8
        chosen = torch.argmax(masked_q, dim=1)
        return chosen, torch.zeros(1), torch.zeros(1), torch.zeros(1)


class MCTSWrapper(nn.Module):
    """Wraps MCTSAgent for GameEvaluator compatibility.

    The evaluator worker calls set_env() via hasattr check before running games,
    so self._env will be the live game env when get_action_and_value() is invoked.
    """

    def __init__(self, num_players: int, simulations: int,
                 ucb_c: float = 1.414, max_depth: int = 50):
        super().__init__()
        from baselines.run_planning import MCTSAgent
        self.agent = MCTSAgent(num_players, simulations, ucb_c, max_depth)
        self._env = None

    def set_env(self, env):
        self._env = env

    def get_action_and_value(self, obs_t, mask_t, action=None):
        if self._env is None:
            raise RuntimeError("MCTSWrapper: call set_env() before inference.")
        chosen = self.agent.search(self._env)
        return (
            torch.tensor([chosen], dtype=torch.long),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
        )


# ── Agent loading ──────────────────────────────────────────────────────────────

def load_dqn(path: str, obs_dim: int, action_dim: int, label: str = "DQN") -> DQNAgent:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"[{label}] Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    agent = DQNAgent(obs_dim=obs_dim, action_dim=action_dim)
    agent.load_state_dict(ckpt["model_state_dict"])
    agent.eval()
    print(f"  [{label}] DQNAgent loaded — {os.path.basename(path)}")
    return agent


# ── Accumulation helpers ───────────────────────────────────────────────────────

def _init_accumulators(agent_names: list) -> dict:
    return {
        "ts":              TrueSkillTracker(agent_names),
        "vp_margin":       VPMarginTracker(agent_names),
        "vp_decomp":       VPDecompositionTracker(agent_names),
        "role_entropy":    RoleEntropyTracker(agent_names),
        "win_counts":      {n: 0   for n in agent_names},
        "win_focal":       {n: 0   for n in agent_names},
        "gp":              {n: 0   for n in agent_names},
        "gp_focal":        {n: 0   for n in agent_names},
        "total_apa_heu":   {n: 0.0 for n in agent_names},
        "total_ppa_heu":   {n: 0.0 for n in agent_names},
        "total_apa_val":   {n: 0.0 for n in agent_names},
        "total_ppa_val":   {n: 0.0 for n in agent_names},
        "total_ranks":     {n: 0   for n in agent_names},
        "all_value_pairs": [],
    }


def _accumulate_ranks(raw_results: list, pool: list, total_ranks: dict) -> None:
    """Accumulate rank sums for AvgRank computation (not handled by _accumulate)."""
    pool_set = set(pool)
    for match in raw_results:
        for name, rank in match["ranks"].items():
            if name in pool_set:
                total_ranks[name] += rank


# ── Tier runners ───────────────────────────────────────────────────────────────

def run_tier1(agent_instances: dict, games_per_perm: int,
              env, obs_dim: int, action_dim: int,
              workers: int | None) -> dict:
    pool = list(agent_instances.keys())
    all_perms = [p for c in itertools.combinations(pool, NUM_PLAYERS)
                 for p in itertools.permutations(c)]
    acc = _init_accumulators(pool)
    evaluator = GameEvaluator(env, obs_dim, action_dim)
    t0 = time.time()

    for idx, perm in enumerate(all_perms):
        t_perm = time.time()
        res = evaluator.run_permutation_parallel(
            perm, agent_instances, games_per_perm, workers
        )
        _accumulate(
            res["raw_results"], list(perm),
            acc["ts"], acc["vp_margin"], acc["vp_decomp"], acc["role_entropy"],
            acc["win_counts"], acc["win_focal"],
            acc["gp"],         acc["gp_focal"],
            acc["total_apa_heu"], acc["total_ppa_heu"],
            acc["total_apa_val"], acc["total_ppa_val"],
            focal_agents=set(pool),
            all_value_pairs=acc["all_value_pairs"],
        )
        _accumulate_ranks(res["raw_results"], list(perm), acc["total_ranks"])
        elapsed = time.time() - t_perm
        print(f"  [{idx+1:3d}/{len(all_perms)}] {perm} … "
              f"{res['total_games']} games … done ({elapsed:.1f}s)")

    print(f"\n  Tier 1 elapsed: {time.time() - t0:.1f}s")
    return acc


def run_tier2(mcts_agent, anchor_agents: dict,
              tier1_ratings: dict,
              mcts_games: int,
              env, obs_dim: int, action_dim: int,
              workers: int | None) -> dict:
    agent_instances = {"MCTS": mcts_agent, **anchor_agents}
    pool = list(agent_instances.keys())
    all_perms = [p for c in itertools.combinations(pool, NUM_PLAYERS)
                 for p in itertools.permutations(c)]
    acc = _init_accumulators(pool)

    for name in anchor_agents:
        if name in tier1_ratings:
            r = tier1_ratings[name]
            acc["ts"].ratings[name] = acc["ts"].env.create_rating(
                mu=r["mu"], sigma=r["sigma"]
            )

    evaluator = GameEvaluator(env, obs_dim, action_dim)
    t0 = time.time()

    for idx, perm in enumerate(all_perms):
        t_perm = time.time()
        res = evaluator.run_permutation_parallel(
            perm, agent_instances, mcts_games, workers
        )
        _accumulate(
            res["raw_results"], list(perm),
            acc["ts"], acc["vp_margin"], acc["vp_decomp"], acc["role_entropy"],
            acc["win_counts"], acc["win_focal"],
            acc["gp"],         acc["gp_focal"],
            acc["total_apa_heu"], acc["total_ppa_heu"],
            acc["total_apa_val"], acc["total_ppa_val"],
            focal_agents={"MCTS"},
            all_value_pairs=acc["all_value_pairs"],
        )
        _accumulate_ranks(res["raw_results"], list(perm), acc["total_ranks"])
        elapsed = time.time() - t_perm
        print(f"  [{idx+1:2d}/{len(all_perms)}] {perm} … "
              f"{res['total_games']} games … done ({elapsed:.1f}s)")

    print(f"\n  Tier 2 elapsed: {time.time() - t0:.1f}s")
    return acc


# ── Output helpers ─────────────────────────────────────────────────────────────

def _print_preliminary(acc: dict, title: str):
    ratings = acc["ts"].get_ratings_dict()
    pool = list(ratings.keys())
    print(f"\n[{title}]")
    print(f"  {'Agent':<16} {'μ':>7} {'σ':>6}  {'Win%':>6}  {'AvgRank':>7}")
    print("  " + "─" * 50)
    for name in sorted(pool, key=lambda n: ratings[n]["mu"], reverse=True):
        g    = max(1, acc["gp"][name])
        mu   = ratings[name]["mu"]
        sig  = ratings[name]["sigma"]
        winp = acc["win_counts"][name] / g * 100
        avgr = acc["total_ranks"][name] / g
        print(f"  {name:<16} {mu:>7.2f} {sig:>6.2f}  {winp:>5.1f}%  {avgr:>7.2f}")


def generate_csv(report_dir: str, tier1_data: dict,
                 tier2_data: dict | None = None) -> pd.DataFrame:
    rows = []

    def _build_rows(acc: dict, tier_label: str, names_filter=None):
        ratings   = acc["ts"].get_ratings_dict()
        vp_avgs   = acc["vp_decomp"].get_averages()
        entropies = acc["role_entropy"].get_entropies()
        for name in (names_filter if names_filter is not None else ratings.keys()):
            if name not in ratings:
                continue
            g = max(1, acc["gp"][name])
            rows.append({
                "Agent":           name,
                "TrueSkill_Mu":    round(ratings[name]["mu"], 2),
                "TrueSkill_Sigma": round(ratings[name]["sigma"], 2),
                "WinRate(%)":      round(acc["win_counts"][name] / g * 100, 1),
                "AvgRank":         round(acc["total_ranks"][name] / g, 2),
                "AvgVP_Total":     round(vp_avgs[name]["shipping"] + vp_avgs[name]["building"], 2),
                "AvgVP_Shipping":  round(vp_avgs[name]["shipping"], 2),
                "AvgVP_Building":  round(vp_avgs[name]["building"], 2),
                "Avg_APA_Heu":     round(acc["total_apa_heu"][name] / g, 2),
                "Avg_PPA_Heu":     round(acc["total_ppa_heu"][name] / g, 2),
                "RoleEntropy":     round(entropies[name], 3),
                "Tier":            tier_label,
            })

    _build_rows(tier1_data, "1")
    if tier2_data is not None:
        _build_rows(tier2_data, "2(MCTS)", names_filter=["MCTS"])

    df = pd.DataFrame(rows).sort_values("TrueSkill_Mu", ascending=False)
    os.makedirs(report_dir, exist_ok=True)
    csv_path = os.path.join(report_dir, "metrics_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  CSV → {csv_path}")
    print(df.to_string(index=False))
    return df


def save_plots(report_dir: str, tier1_data: dict, tier2_data: dict | None = None):
    os.makedirs(report_dir, exist_ok=True)
    t1_ratings = tier1_data["ts"].get_ratings_dict()
    pool = list(t1_ratings.keys())

    save_trueskill_plot(t1_ratings,
                        os.path.join(report_dir, "trueskill_ranking.png"))
    save_vp_margin_boxplot(tier1_data["vp_margin"].vp_margins,
                           os.path.join(report_dir, "vp_margins_violin.png"))
    save_vp_decomposition_plot(tier1_data["vp_decomp"].get_averages(),
                               os.path.join(report_dir, "vp_decomposition.png"))
    save_role_selection_plot(tier1_data["role_entropy"].get_distributions(),
                             os.path.join(report_dir, "role_selection_heatmap.png"))

    win_rates = {
        n: tier1_data["win_counts"][n] / max(1, tier1_data["gp"][n]) * 100
        for n in pool
    }
    save_winrate_plot(win_rates, os.path.join(report_dir, "win_rates.png"))

    apa_ppa_data = [
        {
            "Agent":       n,
            "Avg_APA":     tier1_data["total_apa_heu"][n] / max(1, tier1_data["gp"][n]),
            "Avg_PPA":     tier1_data["total_ppa_heu"][n] / max(1, tier1_data["gp"][n]),
            "TrueSkill_Mu": t1_ratings[n]["mu"],
        }
        for n in pool
    ]
    save_apa_ppa_correlation_plot(apa_ppa_data,
                                  os.path.join(report_dir, "apa_ppa_bubble.png"))
    save_value_network_vs_heuristic_plot(
        tier1_data["all_value_pairs"],
        os.path.join(report_dir, "value_network_vs_heuristic.png"),
    )

    if tier2_data is not None:
        t2_ratings = tier2_data["ts"].get_ratings_dict()
        save_trueskill_plot(t2_ratings,
                            os.path.join(report_dir, "trueskill_with_mcts.png"))
        t2_pool = list(t2_ratings.keys())
        t2_win_rates = {
            n: tier2_data["win_counts"][n] / max(1, tier2_data["gp"][n]) * 100
            for n in t2_pool
        }
        save_winrate_plot(t2_win_rates,
                          os.path.join(report_dir, "win_rates_tier2.png"),
                          title="Tier 2 Win Rate (MCTS vs Anchors)")

    print(f"  Plots saved → {report_dir}/")


def save_config(report_dir: str, args, tier1_data: dict,
                tier2_data: dict | None = None):
    os.makedirs(report_dir, exist_ok=True)
    config = {
        "timestamp":        time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ppo_path":         args.ppo_path,
        "dqn_path":         args.dqn_path,
        "games_per_perm":   args.games_per_perm,
        "mcts_simulations": args.mcts_simulations,
        "mcts_games":       args.mcts_games,
        "tier1_total_games": sum(tier1_data["gp"].values()) // NUM_PLAYERS,
        "tier2_total_games": (
            sum(tier2_data["gp"].values()) // NUM_PLAYERS if tier2_data else 0
        ),
        "agents": list(tier1_data["gp"].keys()) + (["MCTS"] if tier2_data else []),
    }
    path = os.path.join(report_dir, "tournament_config.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"  Config → {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Full Tournament Evaluation for Puerto Rico RL Benchmark"
    )
    p.add_argument("--ppo-path",         type=str, required=True,
                   help="PPO agent checkpoint (.pth)")
    p.add_argument("--dqn-path",         type=str, default=None,
                   help="DQN agent checkpoint (.pt) — optional")
    p.add_argument("--games-per-perm",   type=int, default=200,
                   help="Tier 1 games per permutation")
    p.add_argument("--mcts-simulations", type=int, default=200,
                   help="MCTS simulations per move")
    p.add_argument("--mcts-games",       type=int, default=50,
                   help="Tier 2 games per permutation")
    p.add_argument("--mcts-ucb-c",       type=float, default=1.414,
                   help="MCTS UCB exploration constant")
    p.add_argument("--workers",          type=int, default=None,
                   help="Parallel worker count (default: CPU auto-detect)")
    p.add_argument("--report-tag",       type=str, default="",
                   help="Output directory suffix")
    p.add_argument("--skip-mcts",        action="store_true",
                   help="Skip Tier 2 (MCTS)")
    p.add_argument("--dry-run",          action="store_true",
                   help="1 game per permutation (sanity check)")
    return p.parse_args()


def main():
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    args = parse_args()

    if args.dry_run:
        print("[DRY RUN] Overriding games_per_perm=1, mcts_games=1")
        args.games_per_perm = 1
        args.mcts_games     = 1

    env = PuertoRicoEnv(num_players=NUM_PLAYERS, max_game_steps=1500)
    obs_dim    = env.observation_space("player_0")["observation"].shape[0]
    action_dim = ACTION_DIM

    print(f"  obs_dim={obs_dim}, action_dim={action_dim}")

    # ── Load agents ────────────────────────────────────────────────────────────
    ppo = load_ppo(args.ppo_path, obs_dim, action_dim, "PPO")
    ppo.eval()
    ppo.share_memory()

    av  = ActionValueAgent(action_dim).eval()
    sr  = ShippingRushAgent(action_dim, fixed_strategy=0).eval()
    tb  = TradeBuildingAgent(action_dim).eval()
    rb  = RandomBot(action_dim).eval()
    for a in (av, sr, tb, rb):
        a.share_memory()

    dqn = None
    if args.dqn_path:
        dqn = load_dqn(args.dqn_path, obs_dim, action_dim, "DQN")
        dqn.share_memory()
    else:
        print("  [WARNING] No --dqn-path provided — running Tier 1 with 5 agents")

    tier1_instances: dict = {
        "PPO":          ppo,
        "ActionValue":  av,
        "ShippingRush": sr,
        "TradeBuilding": tb,
        "Random":       rb,
    }
    if dqn is not None:
        tier1_instances["DQN"] = dqn

    # ── Header ────────────────────────────────────────────────────────────────
    n_agents = len(tier1_instances)
    import math
    n_combos = math.comb(n_agents, NUM_PLAYERS)
    n_perms  = n_combos * 6
    t1_total = n_perms * args.games_per_perm
    sep = "═" * 62
    print(f"\n{sep}")
    print("  Puerto Rico RL — Full Tournament Evaluation")
    print(f"  Tier 1: {n_agents}-way Round-Robin  |  "
          f"{n_combos} combos × 6 perms × {args.games_per_perm} games")
    print(f"  Total Tier 1 games: {t1_total:,}")
    print(sep)

    # ── Tier 1 ────────────────────────────────────────────────────────────────
    print("\n[TIER 1]")
    tier1_data = run_tier1(
        tier1_instances, args.games_per_perm,
        env, obs_dim, action_dim, args.workers,
    )
    _print_preliminary(tier1_data, "TIER 1 RESULTS")

    # ── Tier 2 ────────────────────────────────────────────────────────────────
    tier2_data = None
    if not args.skip_mcts:
        t2_total = 4 * 6 * args.mcts_games
        print(f"\n{sep}")
        print(f"  [TIER 2: MCTS Integration]")
        print(f"  4 combos × 6 perms × {args.mcts_games} games = {t2_total:,} games")
        print(sep)

        mcts = MCTSWrapper(NUM_PLAYERS, args.mcts_simulations, args.mcts_ucb_c)
        anchor_agents = {
            "ActionValue":  av,
            "ShippingRush": sr,
            "Random":       rb,
        }
        tier1_ratings = tier1_data["ts"].get_ratings_dict()
        tier2_data = run_tier2(
            mcts, anchor_agents, tier1_ratings,
            args.mcts_games, env, obs_dim, action_dim, args.workers,
        )
        _print_preliminary(tier2_data, "TIER 2 RESULTS (MCTS Integration)")

    # ── Save outputs ───────────────────────────────────────────────────────────
    tag = f"_{args.report_tag}" if args.report_tag else ""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_dir = os.path.join("report", f"FullTournament_{timestamp}{tag}")

    print(f"\n{sep}")
    print(f"  Saving report → {report_dir}")
    print(sep)

    generate_csv(report_dir, tier1_data, tier2_data)
    save_plots(report_dir, tier1_data, tier2_data)
    save_config(report_dir, args, tier1_data, tier2_data)

    print(f"\n  Done. Report directory: {report_dir}")


if __name__ == "__main__":
    main()
