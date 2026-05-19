"""
Action Coupling Experiment for Puerto Rico RL Benchmark
================================================================

This experiment tests the hypothesis that a player's performance is significantly 
influenced by the identity (and thus the decisions) of the player to their immediate left.
In Puerto Rico, the player to your left plays before you. When they select a role, 
they execute it with a privilege, and you are immediately forced to execute that role 
without privilege.

Configuration:
- Base Agent A is always Player 1 (P1).
- Case 1 (Left=Random): P0=Random, P1=A(AVA), P2=B(AVA)
  -> A's left player (playing before A) is Random.
- Case 2 (Left=AVA): P0=B(AVA), P1=A(AVA), P2=Random
  -> A's left player (playing before A) is a strong Heuristic agent (AVA).

We measure:
- Agent A's Win Rate
- Agent A's Average VP and VP Standard Deviation
- T-test between the VP distributions of the two cases
- The frequency of roles selected by P0 (the Left Player).
"""

import sys
import os
import json
import random
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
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

ROLES_3P = [r.name for r in [
    Role.SETTLER, Role.MAYOR, Role.BUILDER,
    Role.CRAFTSMAN, Role.TRADER, Role.CAPTAIN,
]]

CASE_LABELS = {
    "Case_1": "Case 1\n(Left = Random)",
    "Case_2": "Case 2\n(Left = AVA)",
}
CASE_COLORS = {"Case_1": "#4C9BE8", "Case_2": "#E8714C"}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

# ─── Helpers ─────────────────────────────────────────────────────────────────

def _agent_act(agent: ActionValueAgent, mask: np.ndarray) -> int:
    mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
    obs_t  = torch.zeros(1, 1)
    action_t, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
    return int(action_t.item())

# ─── Core: Run one Case ───────────────────────────────────────────────────────

def run_case(case_name: str, n_episodes: int) -> dict:
    """
    Case 1: P0=Random, P1=A(AVA), P2=B(AVA)
    Case 2: P0=B(AVA), P1=A(AVA), P2=Random
    """
    env = PuertoRicoEnv(
        num_players=NUM_PLAYERS,
        max_game_steps=MAX_STEPS,
        random_seed_mode=True,
        doubloon_per_round=1,
    )

    agent_A = ActionValueAgent(); agent_A.set_env(env); agent_A.eval()
    agent_B = ActionValueAgent(); agent_B.set_env(env); agent_B.eval()

    wins               = []
    vp_scores          = []
    ranks              = []
    
    # Track which roles P0 (the Left player of A) selects
    left_player_role_picks = {r: 0 for r in ROLES_3P}

    t_start = time.time()

    for ep in range(n_episodes):
        if (ep + 1) % 100 == 0:
            elapsed = time.time() - t_start
            print(f"  {case_name}: {ep+1}/{n_episodes} [{elapsed:.1f}s]")

        env.reset()

        while env.agents:
            agent_name = env.agent_selection
            obs, _, termination, truncation, _ = env.last()

            if termination or truncation:
                env.step(None)
                continue

            mask          = obs["action_mask"]
            valid_actions = np.where(mask == 1)[0].tolist()
            player_idx    = env.agent_name_mapping[agent_name]

            is_role_sel = len(valid_actions) > 0 and all(a <= 7 for a in valid_actions)

            # Determine action based on player identity in the current case
            action = None
            if case_name == "Case_1":
                if player_idx == 0:
                    action = random.choice(valid_actions)
                elif player_idx == 1:
                    action = _agent_act(agent_A, mask)
                else:
                    action = _agent_act(agent_B, mask)
            elif case_name == "Case_2":
                if player_idx == 2:
                    action = random.choice(valid_actions)
                elif player_idx == 1:
                    action = _agent_act(agent_A, mask)
                else:
                    action = _agent_act(agent_B, mask)

            if is_role_sel and player_idx == 0 and 0 <= action <= 7:
                rname = Role(action).name
                if rname in left_player_role_picks:
                    left_player_role_picks[rname] += 1

            env.step(action)

        # ── Episode results ───────────────────────────────────────────────
        scores = env.game.get_scores()
        # scores is list of (vp, tie_breaker, doubloons, goods, total_buildings)
        totals = [vp + tb * 0.0001 for vp, tb, _, _, _ in scores]
        
        # P1 is always Agent A
        base_total = totals[1]
        base_rank  = 1 + sum(1 for t in totals if t > base_total)
        base_vp    = scores[1][0]

        wins.append(base_rank == 1)
        vp_scores.append(base_vp)
        ranks.append(base_rank)

    elapsed = time.time() - t_start
    print(f"  {case_name}: Done. Win rate={np.mean(wins):.3f}, "
          f"Avg VP={np.mean(vp_scores):.1f}, Std VP={np.std(vp_scores):.2f}, {elapsed:.1f}s")

    return {
        "wins":                wins,
        "vp_scores":           vp_scores,
        "ranks":               ranks,
        "left_player_picks":   left_player_role_picks,
    }


# ─── Visualization ────────────────────────────────────────────────────────────

def plot_results(all_results: dict, results_dir: str):
    os.makedirs(results_dir, exist_ok=True)
    CASES = ["Case_1", "Case_2"]
    
    vp_c1 = all_results["Case_1"]["vp_scores"]
    vp_c2 = all_results["Case_2"]["vp_scores"]
    
    t_stat, p_val = stats.ttest_ind(vp_c1, vp_c2, equal_var=False)
    sig_text = f"T-test p-value: {p_val:.2e}"
    if p_val < 0.05:
        sig_text += " (Significant ***)"
    else:
        sig_text += " (Not Significant)"

    # ── Plot 1: Win Rate + VP Distribution ────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Action-Coupling Effect: Influence of the Left Player\n"
        f"Agent A (P1) vs. Random & AVA  |  {sig_text}",
        fontsize=12, fontweight="bold", color="#111")

    ax = axes[0]
    ax.set_facecolor("#F8F8F8")
    for sp in ax.spines.values(): sp.set_edgecolor("#CCCCCC")
    wr = [np.mean(all_results[c]["wins"]) for c in CASES]
    bars = ax.bar(CASES, wr, color=[CASE_COLORS[c] for c in CASES],
                  width=0.45, edgecolor="white")
    for bar, val in zip(bars, wr):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color="#333")
    ax.set_ylim(0, max(wr) * 1.3 + 0.05)
    ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
    ax.set_ylabel("Win Rate of Agent A", fontsize=10)
    ax.set_title("Win Rate", fontsize=11, fontweight="bold", color="#111")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)

    ax = axes[1]
    ax.set_facecolor("#F8F8F8")
    for sp in ax.spines.values(): sp.set_edgecolor("#CCCCCC")
    vp_data = [all_results[c]["vp_scores"] for c in CASES]
    bp = ax.boxplot(vp_data, patch_artist=True,
                    medianprops=dict(color="#333", linewidth=2),
                    whiskerprops=dict(color="#888"),
                    capprops=dict(color="#888"),
                    flierprops=dict(marker="o", markersize=2, alpha=0.4))
    for patch, case in zip(bp["boxes"], CASES):
        patch.set_facecolor(CASE_COLORS[case])
        patch.set_alpha(0.75)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
    ax.set_ylabel("Final VP of Agent A", fontsize=10)
    
    # Text annotation for Std Dev
    std_1 = np.std(vp_c1)
    std_2 = np.std(vp_c2)
    ax.text(1, np.min(vp_c1)-1, f"Std: {std_1:.2f}", ha="center", va="top", fontsize=9, color="#555")
    ax.text(2, np.min(vp_c2)-1, f"Std: {std_2:.2f}", ha="center", va="top", fontsize=9, color="#555")

    ax.set_title("VP Distribution & Variance", fontsize=11, fontweight="bold", color="#111")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)

    plt.tight_layout()
    p1 = os.path.join(results_dir, "coupling_plot_winrate_vp.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot saved] {p1}")

    # ── Plot 2: Roles Selected by Left Player ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8F8F8")
    for sp in ax.spines.values(): sp.set_edgecolor("#CCCCCC")
    x = np.arange(len(ROLES_3P))
    w = 0.35
    for case, offset in zip(CASES, [-w/2, w/2]):
        counts = [all_results[case]["left_player_picks"].get(r, 0) for r in ROLES_3P]
        ax.bar(x + offset, counts, w,
               label=CASE_LABELS[case].replace("\n", " "),
               color=CASE_COLORS[case], alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(ROLES_3P, fontsize=10)
    ax.set_ylabel("Total Times Selected by Left Player", fontsize=10)
    ax.set_title("Roles Selected by Left Player (Forced onto Agent A)\n"
                 "Shows what A is forced to do immediately after P0",
                 fontsize=11, fontweight="bold", color="#111")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)
    plt.tight_layout()
    p2 = os.path.join(results_dir, "coupling_plot_forced_roles.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot saved] {p2}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = {}
    total_start = time.time()

    for case_name in ["Case_1", "Case_2"]:
        print(f"\n{'='*60}")
        print(f"Running {case_name} (n_episodes={N_EPISODES})")
        print(f"{'='*60}")
        all_results[case_name] = run_case(case_name, N_EPISODES)

    print(f"\nTotal elapsed: {time.time() - total_start:.1f}s")

    # ── Calculate T-test ──────────────────────────────────────────────────
    vp_c1 = all_results["Case_1"]["vp_scores"]
    vp_c2 = all_results["Case_2"]["vp_scores"]
    t_stat, p_val = stats.ttest_ind(vp_c1, vp_c2, equal_var=False)
    
    print("\n[Statistical Analysis]")
    print(f"  T-statistic: {t_stat:.4f}")
    print(f"  P-value:     {p_val:.4e}")
    if p_val < 0.05:
        print("  => The difference in VP is STATISTICALLY SIGNIFICANT.")
    else:
        print("  => The difference in VP is NOT statistically significant.")

    # ── Save JSON ─────────────────────────────────────────────────────────
    def _conv(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        return obj

    serializable = {}
    for case, res in all_results.items():
        serializable[case] = {
            "n_episodes":          N_EPISODES,
            "win_rate":            float(np.mean(res["wins"])),
            "avg_vp":              float(np.mean(res["vp_scores"])),
            "std_vp":              float(np.std(res["vp_scores"])),
            "rank_distribution":   {
                "1st": res["ranks"].count(1),
                "2nd": res["ranks"].count(2),
                "3rd": res["ranks"].count(3),
            },
            "left_player_picks":   res["left_player_picks"],
            "vp_scores":           [int(v) for v in res["vp_scores"]],
        }
    
    serializable["statistics"] = {
        "t_statistic": t_stat,
        "p_value": p_val,
        "significant": bool(p_val < 0.05)
    }

    json_path = os.path.join(RESULTS_DIR, "coupling_effect_raw.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=_conv)
    print(f"\n[JSON saved] {json_path}")

    plot_results(all_results, RESULTS_DIR)
    print("\n=== Action Coupling Experiment Complete ===")


if __name__ == "__main__":
    main()
