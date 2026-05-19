"""
Action Drafting Effect Experiment for Puerto Rico RL Benchmark
==============================================================

목적:
    Role Selection에서 왼쪽 플레이어(기준 Agent보다 먼저 역할을 선택하는 플레이어)의
    전략이 기준 Agent의 성능에 미치는 영향을 측정한다.

    "왼쪽" 정의: left_idx = (base_idx - 1 + 3) % 3
    Governor는 매 라운드 오른쪽(+1 mod 3)으로 순환한다.
    따라서 왼쪽 플레이어는 약 2/3 라운드에서 기준 Agent보다 먼저 Role을 선택한다.
    (기준 Agent가 Governor인 1/3 라운드는 기준이 먼저 선택)

3-Case 구조:
    - Case A (Random):      왼쪽 플레이어가 유효한 Role 중 무작위 선택
    - Case B (Cooperative): 기준 Agent의 최선 Role을 피하고 자신에게 최적인 Role 선택
    - Case C (Adversarial): 기준 Agent의 최선 Role을 반드시 선점

수집 메트릭:
    - 기준 Agent 승률 (Win Rate)
    - 기준 Agent 최종 VP 분포
    - 기준 Agent Role 선택 빈도 (6 roles)
    - Role Blocking Rate (왼쪽이 먼저 선택한 라운드 중, 기준의 최선 Role을 선점한 비율)
    - Preferred Role Obtainment Rate (왼쪽이 먼저 선택한 라운드 중, 기준이 원래 원하던 Role을 얻은 비율)
"""

import sys
import os
import json
import random
import time
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from agents.action_value_agent import ActionValueAgent
from configs.constants import Role

# ─── Configuration ────────────────────────────────────────────────────────────

N_EPISODES  = 1000
NUM_PLAYERS = 3
MAX_STEPS   = 2000

CASES = ["A", "B", "C"]
CASE_LABELS = {
    "A": "Case A\n(Random Left)",
    "B": "Case B\n(Cooperative Left)",
    "C": "Case C\n(Adversarial Left)",
}
CASE_COLORS = {"A": "#4C9BE8", "B": "#6ABF69", "C": "#E8714C"}

ROLES_3P = [r.name for r in [
    Role.SETTLER, Role.MAYOR, Role.BUILDER,
    Role.CRAFTSMAN, Role.TRADER, Role.CAPTAIN,
]]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# ─── Helper: Compute base agent's preferred role ──────────────────────────────

def _compute_preferred_role(base_agent: ActionValueAgent, game, base_idx: int):
    """
    Returns the Role the base agent would most prefer from currently available roles.
    Uses ActionValueAgent._role_selection_bonus() internally.
    Returns None if no roles are available.
    """
    available = list(game.available_roles)
    if not available:
        return None
    progress = base_agent._game_progress(game)
    decay    = max(0.0, 1.0 - progress)
    scores   = {r: base_agent._role_selection_bonus(game, base_idx, r, decay)
                for r in available}
    return max(scores, key=scores.get)


# ─── Helper: Left agent role selection ───────────────────────────────────────

def _left_role_action(case: str,
                      base_agent: ActionValueAgent,
                      left_agent: ActionValueAgent,
                      game,
                      base_idx: int,
                      left_idx: int,
                      valid_actions: list):
    """
    Determines the left agent's role selection action and the base agent's
    preferred role at this moment (used for blocking/obtainment tracking).

    Returns:
        action (int), base_preferred_role (Role | None)
    """
    available = [Role(a) for a in valid_actions if a <= 7]
    if not available:
        return random.choice(valid_actions), None

    preferred = _compute_preferred_role(base_agent, game, base_idx)

    if case == "A":
        # Random
        return random.choice(valid_actions), preferred

    elif case == "B":
        # Cooperative: avoid base's preferred role; self-optimal from remaining
        remaining = [r for r in available if r != preferred]
        if not remaining:
            # Only one role available — no choice
            return preferred.value, preferred
        progress   = left_agent._game_progress(game)
        decay      = max(0.0, 1.0 - progress)
        self_scores = {r: left_agent._role_selection_bonus(game, left_idx, r, decay)
                       for r in remaining}
        best = max(self_scores, key=self_scores.get)
        return best.value, preferred

    elif case == "C":
        # Adversarial: steal base's preferred role
        if preferred is not None:
            return preferred.value, preferred
        return random.choice(valid_actions), None

    else:
        raise ValueError(f"Unknown case: {case}")


# ─── Helper: Standard ActionValueAgent action ────────────────────────────────

def _agent_act(agent: ActionValueAgent, mask: np.ndarray) -> int:
    mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
    obs_t  = torch.zeros(1, 1)
    action_t, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
    return int(action_t.item())


# ─── Core: Run one Case ───────────────────────────────────────────────────────

def run_case(case_name: str, n_episodes: int) -> dict:
    """
    Run n_episodes for the given case and return aggregated results.

    Metrics collected:
        wins              : [bool] — did base agent finish 1st?
        vp_scores         : [int]  — base agent's final VP
        ranks             : [int]  — base agent's rank (1 = best)
        role_picks        : {role_name: total_count}
        left_first_rounds : int    — total rounds where left picked before base
        blocking_events   : int    — rounds where left took base's preferred role
        preferred_obtained: int    — rounds where base got their originally preferred role
                                    (among left-first rounds only)
    """
    env = PuertoRicoEnv(
        num_players=NUM_PLAYERS,
        max_game_steps=MAX_STEPS,
        random_seed_mode=True,
        doubloon_per_round=1,
    )

    # Three agents — positions assigned randomly each episode
    base_agent  = ActionValueAgent(); base_agent.set_env(env);  base_agent.eval()
    left_agent  = ActionValueAgent(); left_agent.set_env(env);  left_agent.eval()
    right_agent = ActionValueAgent(); right_agent.set_env(env); right_agent.eval()

    wins               = []
    vp_scores          = []
    ranks              = []
    role_picks         = {r: 0 for r in ROLES_3P}
    total_left_first   = 0
    total_blocking     = 0
    total_pref_obtained = 0

    t_start = time.time()

    for ep in range(n_episodes):
        if (ep + 1) % 100 == 0:
            elapsed = time.time() - t_start
            print(f"  Case {case_name}: {ep+1}/{n_episodes} [{elapsed:.1f}s]")

        # ── Position assignment ────────────────────────────────────────────
        base_idx  = random.randint(0, NUM_PLAYERS - 1)
        left_idx  = (base_idx - 1 + NUM_PLAYERS) % NUM_PLAYERS
        right_idx = (base_idx + 1) % NUM_PLAYERS

        player_agents = {
            base_idx:  base_agent,
            left_idx:  left_agent,
            right_idx: right_agent,
        }

        env.reset()

        # ── Per-episode tracking ───────────────────────────────────────────
        ep_role_picks           = {r: 0 for r in ROLES_3P}
        ep_left_first           = 0
        ep_blocking             = 0
        ep_pref_obtained        = 0

        # Round-level tracking (reset when governor changes)
        last_governor                    = env.game.governor_idx
        left_picked_before_base          = False
        base_originally_preferred        = None   # set when left picks first in a round

        # ── Game loop ─────────────────────────────────────────────────────
        while env.agents:
            agent_name = env.agent_selection
            obs, _, termination, truncation, _ = env.last()

            if termination or truncation:
                env.step(None)
                continue

            mask          = obs["action_mask"]
            valid_actions = np.where(mask == 1)[0].tolist()
            player_idx    = env.agent_name_mapping[agent_name]

            # Detect new round (governor index changed)
            current_governor = env.game.governor_idx
            if current_governor != last_governor:
                last_governor             = current_governor
                left_picked_before_base   = False
                base_originally_preferred = None

            # Is this a role-selection step?
            is_role_sel = len(valid_actions) > 0 and all(a <= 7 for a in valid_actions)

            # ── Left agent ────────────────────────────────────────────────
            if player_idx == left_idx and is_role_sel:
                action, base_pref = _left_role_action(
                    case_name, base_agent, left_agent,
                    env.game, base_idx, left_idx, valid_actions
                )
                # Record only the FIRST time left picks before base in this round
                if not left_picked_before_base:
                    left_picked_before_base   = True
                    base_originally_preferred = base_pref
                    ep_left_first += 1
                env.step(action)

            # ── Base agent ────────────────────────────────────────────────
            elif player_idx == base_idx:
                if is_role_sel and left_picked_before_base:
                    # Check if left blocked base's preferred role
                    if (base_originally_preferred is not None
                            and base_originally_preferred not in env.game.available_roles):
                        ep_blocking += 1
                    # Track whether base obtains their originally preferred role
                    action = _agent_act(base_agent, mask)
                    if (base_originally_preferred is not None
                            and action == base_originally_preferred.value):
                        ep_pref_obtained += 1
                    # Record base's role pick
                    if 0 <= action <= 7:
                        role_name = Role(action).name
                        if role_name in ep_role_picks:
                            ep_role_picks[role_name] += 1
                    # Reset round-level tracking
                    left_picked_before_base   = False
                    base_originally_preferred = None
                else:
                    action = _agent_act(base_agent, mask)
                    if is_role_sel and 0 <= action <= 7:
                        role_name = Role(action).name
                        if role_name in ep_role_picks:
                            ep_role_picks[role_name] += 1
                env.step(action)

            # ── Right agent ───────────────────────────────────────────────
            else:
                action = _agent_act(player_agents[player_idx], mask)
                env.step(action)

        # ── Episode end: collect results ───────────────────────────────────
        metrics = env.episode_metrics
        player_stats = metrics.get("player_stats", {})
        base_name    = f"player_{base_idx}"

        scores = env.game.get_scores()
        totals = [vp + tb * 0.0001 for vp, tb, _, _, _ in scores]
        base_total = totals[base_idx]
        base_rank  = 1 + sum(1 for t in totals if t > base_total)
        base_vp    = scores[base_idx][0]

        wins.append(base_rank == 1)
        vp_scores.append(base_vp)
        ranks.append(base_rank)

        for r, cnt in ep_role_picks.items():
            role_picks[r] += cnt

        total_left_first    += ep_left_first
        total_blocking      += ep_blocking
        total_pref_obtained += ep_pref_obtained

    elapsed = time.time() - t_start
    print(f"  Case {case_name}: Done. Win rate={np.mean(wins):.3f}, "
          f"Avg VP={np.mean(vp_scores):.1f}, {elapsed:.1f}s")

    return {
        "wins":               wins,
        "vp_scores":          vp_scores,
        "ranks":              ranks,
        "role_picks":         role_picks,
        "left_first_rounds":  total_left_first,
        "blocking_events":    total_blocking,
        "preferred_obtained": total_pref_obtained,
    }


# ─── Visualization ────────────────────────────────────────────────────────────

def plot_results(all_results: dict, results_dir: str):
    """Generate 3 PNG plots."""
    os.makedirs(results_dir, exist_ok=True)

    # ── Plot 1: Win Rate (bar) + VP Distribution (box) ────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Action Drafting Effect — Base Agent Performance (ActionValueAgent, 1,000 games, 3P)",
                 fontsize=12, fontweight="bold", color="#111")

    # Win Rate
    ax = axes[0]
    ax.set_facecolor("#F8F8F8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")
    wr = [np.mean(all_results[c]["wins"]) for c in CASES]
    bars = ax.bar(CASES, wr,
                  color=[CASE_COLORS[c] for c in CASES],
                  width=0.5, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, wr):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#333")
    ax.set_ylim(0, max(wr) * 1.25 + 0.05)
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
    ax.set_ylabel("Win Rate (1st Place)", fontsize=10, color="#222")
    ax.set_title("Win Rate", fontsize=11, fontweight="bold", color="#111")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)

    # VP Distribution
    ax = axes[1]
    ax.set_facecolor("#F8F8F8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")
    vp_data = [all_results[c]["vp_scores"] for c in CASES]
    bp = ax.boxplot(vp_data, patch_artist=True,
                    medianprops=dict(color="#333", linewidth=2),
                    whiskerprops=dict(color="#888"),
                    capprops=dict(color="#888"),
                    flierprops=dict(marker="o", markersize=2, alpha=0.4))
    for patch, case in zip(bp["boxes"], CASES):
        patch.set_facecolor(CASE_COLORS[case])
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(CASES) + 1))
    ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
    ax.set_ylabel("Final VP (Base Agent)", fontsize=10, color="#222")
    ax.set_title("VP Distribution", fontsize=11, fontweight="bold", color="#111")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)

    plt.tight_layout()
    p1 = os.path.join(results_dir, "plot1_winrate_vp.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot saved] {p1}")

    # ── Plot 2: Role Selection Frequency ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8F8F8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")

    x = np.arange(len(ROLES_3P))
    w = 0.25
    offsets = {"A": -w, "B": 0.0, "C": w}
    for case, offset in offsets.items():
        counts = [all_results[case]["role_picks"].get(r, 0) for r in ROLES_3P]
        ax.bar(x + offset, counts, w,
               label=CASE_LABELS[case].replace("\n", " "),
               color=CASE_COLORS[case], alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(ROLES_3P, fontsize=10, color="#222")
    ax.set_ylabel("Total Role Picks (Base Agent)", fontsize=10, color="#222")
    ax.set_title("Base Agent Role Selection Frequency by Case\n"
                 "(Role preferences shift when left neighbor is adversarial)",
                 fontsize=12, fontweight="bold", color="#111")
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#CCC")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)

    plt.tight_layout()
    p2 = os.path.join(results_dir, "plot2_role_frequency.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot saved] {p2}")

    # ── Plot 3: Role Blocking Rate + Preferred Obtainment Rate ────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Action Drafting Interference Metrics (Rounds where Left Picked First)",
                 fontsize=12, fontweight="bold", color="#111")

    def _safe_rate(numerator, denominator):
        return numerator / denominator if denominator > 0 else 0.0

    blocking_rates = [
        _safe_rate(all_results[c]["blocking_events"],
                   all_results[c]["left_first_rounds"])
        for c in CASES
    ]
    obtained_rates = [
        _safe_rate(all_results[c]["preferred_obtained"],
                   all_results[c]["left_first_rounds"])
        for c in CASES
    ]

    for ax, data, title, ylabel in zip(
        axes,
        [blocking_rates, obtained_rates],
        ["Role Blocking Rate", "Preferred Role Obtainment Rate"],
        ["Blocked / Left-First Rounds", "Obtained / Left-First Rounds"],
    ):
        ax.set_facecolor("#F8F8F8")
        for spine in ax.spines.values():
            spine.set_edgecolor("#CCCCCC")
        bars = ax.bar(CASES, data,
                      color=[CASE_COLORS[c] for c in CASES],
                      width=0.5, edgecolor="white", linewidth=1.2)
        for bar, val in zip(bars, data):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#333")
        ax.set_xticks(range(len(CASES)))
        ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10, color="#222")
        ax.set_title(title, fontsize=11, fontweight="bold", color="#111")
        ax.set_ylim(0, 1.1)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
        ax.set_axisbelow(True)

    plt.tight_layout()
    p3 = os.path.join(results_dir, "plot3_blocking_obtainment.png")
    plt.savefig(p3, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot saved] {p3}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}
    total_start = time.time()

    for case_name in CASES:
        print(f"\n{'='*60}")
        print(f"Running Case {case_name}  ({CASE_LABELS[case_name].replace(chr(10),' ')},  "
              f"n_episodes={N_EPISODES})")
        print(f"{'='*60}")
        all_results[case_name] = run_case(case_name, N_EPISODES)

    print(f"\nTotal elapsed: {time.time() - total_start:.1f}s")

    # ── Sanity Checks ─────────────────────────────────────────────────────
    print("\n[Sanity Check]")
    b_block = all_results["B"]["blocking_events"]
    print(f"  Case B blocking_events = {b_block}  "
          f"{'✓ (should be 0)' if b_block == 0 else '✗ FAIL — cooperative agent stole preferred role!'}")

    for c in CASES:
        wr = np.mean(all_results[c]["wins"])
        lf = all_results[c]["left_first_rounds"]
        print(f"  Case {c}: win_rate={wr:.3f}, left_first_rounds={lf}")

    print(f"  Expected B blocking = 0, C blocking > A blocking")
    c_block_rate = (all_results["C"]["blocking_events"] /
                    max(all_results["C"]["left_first_rounds"], 1))
    a_block_rate = (all_results["A"]["blocking_events"] /
                    max(all_results["A"]["left_first_rounds"], 1))
    print(f"  Case A blocking rate = {a_block_rate:.3f}, "
          f"Case C blocking rate = {c_block_rate:.3f}  "
          f"{'✓' if c_block_rate > a_block_rate else '✗'}")

    # ── Save JSON ─────────────────────────────────────────────────────────
    def _convert(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        return obj

    serializable = {}
    for case, res in all_results.items():
        left_first = res["left_first_rounds"]
        serializable[case] = {
            "n_episodes":          N_EPISODES,
            "win_rate":            float(np.mean(res["wins"])),
            "avg_vp":              float(np.mean(res["vp_scores"])),
            "std_vp":              float(np.std(res["vp_scores"])),
            "rank_distribution":   {
                "1st": int(res["ranks"].count(1)),
                "2nd": int(res["ranks"].count(2)),
                "3rd": int(res["ranks"].count(3)),
            },
            "role_picks":          res["role_picks"],
            "left_first_rounds":   left_first,
            "blocking_events":     res["blocking_events"],
            "blocking_rate":       res["blocking_events"] / max(left_first, 1),
            "preferred_obtained":  res["preferred_obtained"],
            "preferred_obtained_rate": res["preferred_obtained"] / max(left_first, 1),
            "vp_scores":           [int(v) for v in res["vp_scores"]],
        }

    json_path = os.path.join(RESULTS_DIR, "action_drafting_raw.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=_convert)
    print(f"\n[JSON saved] {json_path}")

    # ── Plots ─────────────────────────────────────────────────────────────
    plot_results(all_results, RESULTS_DIR)

    print("\n=== Action Drafting Experiment Complete ===")


if __name__ == "__main__":
    main()
