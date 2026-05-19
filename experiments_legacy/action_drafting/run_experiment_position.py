"""
Action Drafting Position Experiment for Puerto Rico RL Benchmark
================================================================

구성: [Random(0), ActionValue(1), ActionValue(2)]  고정
Case A: base = player_1  (Random 바로 오른쪽)
Case B: base = player_2  (Random 바로 왼쪽 = 두 칸 오른쪽)

Pick order per governor (governor는 매 라운드 +1 순환):
  gov=0(Random): Random → p1 → p2
  gov=1:         p1     → p2 → Random
  gov=2:         p2     → Random → p1

Case A (base=1): Random이 base 전에 선택 → gov=0,2 (2/3라운드)
Case B (base=2): base가 마지막 선택       → gov=0 (1/3라운드)
                 base가 두번째 선택       → gov=1 (1/3라운드)
                 base가 첫번째 선택       → gov=2 (1/3라운드)
"""

import sys
import os
import json
import random
import time
import numpy as np
import matplotlib.pyplot as plt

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

# Fixed composition: player_0=Random, player_1=AVA, player_2=AVA
RANDOM_IDX = 0
CASE_BASE  = {"A": 1, "B": 2}  # base agent's player index per case

ROLES_3P = [r.name for r in [
    Role.SETTLER, Role.MAYOR, Role.BUILDER,
    Role.CRAFTSMAN, Role.TRADER, Role.CAPTAIN,
]]

CASE_LABELS = {
    "A": "Case A\n(base=P1, Immediate Right of Random)",
    "B": "Case B\n(base=P2, Immediate Left of Random)",
}
CASE_COLORS = {"A": "#4C9BE8", "B": "#E8714C"}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _agent_act(agent: ActionValueAgent, mask: np.ndarray) -> int:
    mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
    obs_t  = torch.zeros(1, 1)
    action_t, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
    return int(action_t.item())


def _compute_preferred_role(base_agent: ActionValueAgent, game, base_idx: int):
    available = list(game.available_roles)
    if not available:
        return None
    progress = base_agent._game_progress(game)
    decay    = max(0.0, 1.0 - progress)
    scores   = {r: base_agent._role_selection_bonus(game, base_idx, r, decay)
                for r in available}
    return max(scores, key=scores.get)


# ─── Core: Run one Case ───────────────────────────────────────────────────────

def run_case(case_name: str, n_episodes: int) -> dict:
    """
    Fixed layout: player_0=Random, player_1=AVA, player_2=AVA
    base_idx = CASE_BASE[case_name]
    """
    base_idx  = CASE_BASE[case_name]
    other_ava = 1 if base_idx == 2 else 2  # the non-base AVA index

    env = PuertoRicoEnv(
        num_players=NUM_PLAYERS,
        max_game_steps=MAX_STEPS,
        random_seed_mode=True,
        doubloon_per_round=1,
    )

    base_agent  = ActionValueAgent(); base_agent.set_env(env);  base_agent.eval()
    other_agent = ActionValueAgent(); other_agent.set_env(env); other_agent.eval()

    wins               = []
    vp_scores          = []
    ranks              = []
    role_picks         = {r: 0 for r in ROLES_3P}
    total_random_first = 0   # rounds where Random picked before base
    total_blocking     = 0   # rounds where Random took base's preferred role
    total_pref_obtained = 0  # rounds where base got originally-preferred role

    t_start = time.time()

    for ep in range(n_episodes):
        if (ep + 1) % 100 == 0:
            elapsed = time.time() - t_start
            print(f"  Case {case_name}: {ep+1}/{n_episodes} [{elapsed:.1f}s]")

        env.reset()

        # Round-level tracking
        last_governor         = env.game.governor_idx
        random_picked_first   = False      # did Random pick before base this round?
        base_orig_preferred   = None       # base's preferred role at moment Random picked

        ep_left_first  = 0
        ep_blocking    = 0
        ep_pref_obtained = 0

        while env.agents:
            agent_name = env.agent_selection
            obs, _, termination, truncation, _ = env.last()

            if termination or truncation:
                env.step(None)
                continue

            mask          = obs["action_mask"]
            valid_actions = np.where(mask == 1)[0].tolist()
            player_idx    = env.agent_name_mapping[agent_name]

            # New round detection
            current_governor = env.game.governor_idx
            if current_governor != last_governor:
                last_governor       = current_governor
                random_picked_first = False
                base_orig_preferred = None

            is_role_sel = len(valid_actions) > 0 and all(a <= 7 for a in valid_actions)

            # ── Random agent (player_0) ───────────────────────────────────
            if player_idx == RANDOM_IDX:
                if is_role_sel and not random_picked_first:
                    # Record base's preferred role before Random picks
                    base_orig_preferred = _compute_preferred_role(
                        base_agent, env.game, base_idx)
                    random_picked_first = True
                    ep_left_first += 1
                action = random.choice(valid_actions)
                env.step(action)

            # ── Base agent ────────────────────────────────────────────────
            elif player_idx == base_idx:
                action = _agent_act(base_agent, mask)
                if is_role_sel and random_picked_first:
                    # Was base's original preference blocked?
                    if (base_orig_preferred is not None
                            and base_orig_preferred not in env.game.available_roles):
                        ep_blocking += 1
                    # Did base obtain its originally preferred role?
                    if (base_orig_preferred is not None
                            and action == base_orig_preferred.value):
                        ep_pref_obtained += 1
                    # Reset round tracking
                    random_picked_first = False
                    base_orig_preferred = None
                if is_role_sel and 0 <= action <= 7:
                    rname = Role(action).name
                    if rname in role_picks:
                        role_picks[rname] += 1
                env.step(action)

            # ── Other AVA agent ───────────────────────────────────────────
            else:
                action = _agent_act(other_agent, mask)
                env.step(action)

        # ── Episode results ───────────────────────────────────────────────
        scores = env.game.get_scores()
        totals = [vp + tb * 0.0001 for vp, tb, _, _, _ in scores]
        base_total = totals[base_idx]
        base_rank  = 1 + sum(1 for t in totals if t > base_total)
        base_vp    = scores[base_idx][0]

        wins.append(base_rank == 1)
        vp_scores.append(base_vp)
        ranks.append(base_rank)
        total_random_first  += ep_left_first
        total_blocking      += ep_blocking
        total_pref_obtained += ep_pref_obtained

    elapsed = time.time() - t_start
    print(f"  Case {case_name}: Done. Win rate={np.mean(wins):.3f}, "
          f"Avg VP={np.mean(vp_scores):.1f}, {elapsed:.1f}s")

    return {
        "wins":                wins,
        "vp_scores":           vp_scores,
        "ranks":               ranks,
        "role_picks":          role_picks,
        "random_first_rounds": total_random_first,
        "blocking_events":     total_blocking,
        "preferred_obtained":  total_pref_obtained,
    }


# ─── Visualization ────────────────────────────────────────────────────────────

def plot_results(all_results: dict, results_dir: str):
    os.makedirs(results_dir, exist_ok=True)

    CASES = ["A", "B"]

    def _rate(num, den):
        return num / den if den > 0 else 0.0

    # ── Plot 1: Win Rate + VP Distribution ────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Action Drafting Position Effect — [Random(P0), AVA(P1), AVA(P2)]\n"
        "Case A: base=P1 (right of Random)  |  Case B: base=P2 (left of Random)",
        fontsize=11, fontweight="bold", color="#111")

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
    ax.set_ylabel("Win Rate (1st Place)", fontsize=10)
    ax.set_title("Win Rate", fontsize=11, fontweight="bold", color="#111")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)
    ax.axhline(y=1/3, color="#999", linestyle=":", linewidth=1.5,
               label="Expected (1/3)")
    ax.legend(fontsize=8)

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
    ax.set_ylabel("Final VP (Base Agent)", fontsize=10)
    ax.set_title("VP Distribution", fontsize=11, fontweight="bold", color="#111")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)

    plt.tight_layout()
    p1 = os.path.join(results_dir, "position_plot1_winrate_vp.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot saved] {p1}")

    # ── Plot 2: Role Selection Frequency ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8F8F8")
    for sp in ax.spines.values(): sp.set_edgecolor("#CCCCCC")
    x = np.arange(len(ROLES_3P))
    w = 0.35
    for case, offset in zip(CASES, [-w/2, w/2]):
        counts = [all_results[case]["role_picks"].get(r, 0) for r in ROLES_3P]
        ax.bar(x + offset, counts, w,
               label=CASE_LABELS[case].replace("\n", " "),
               color=CASE_COLORS[case], alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(ROLES_3P, fontsize=10)
    ax.set_ylabel("Total Role Picks (Base Agent)", fontsize=10)
    ax.set_title("Base Agent Role Selection Frequency by Position\n"
                 "(Position relative to Random agent changes available roles)",
                 fontsize=11, fontweight="bold", color="#111")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)
    plt.tight_layout()
    p2 = os.path.join(results_dir, "position_plot2_role_freq.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot saved] {p2}")

    # ── Plot 3: Blocking Rate + Preferred Obtainment ──────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Random Agent Interference: Blocking & Obtainment Rate\n"
                 "(Only rounds where Random picked before base)",
                 fontsize=11, fontweight="bold", color="#111")

    blocking_rates  = [_rate(all_results[c]["blocking_events"],
                             all_results[c]["random_first_rounds"]) for c in CASES]
    obtained_rates  = [_rate(all_results[c]["preferred_obtained"],
                             all_results[c]["random_first_rounds"]) for c in CASES]

    for ax, data, title, ylabel in zip(
        axes,
        [blocking_rates, obtained_rates],
        ["Random Blocking Rate\n(Base's preferred role taken by Random)",
         "Preferred Role Obtainment Rate\n(Base got originally-preferred role)"],
        ["Blocking / Random-First Rounds", "Obtained / Random-First Rounds"],
    ):
        ax.set_facecolor("#F8F8F8")
        for sp in ax.spines.values(): sp.set_edgecolor("#CCCCCC")
        bars = ax.bar(range(len(CASES)), data, color=[CASE_COLORS[c] for c in CASES],
                      width=0.45, edgecolor="white")
        for bar, val in zip(bars, data):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color="#333")
        ax.set_xticks(range(len(CASES)))
        ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold", color="#111")
        ax.set_ylim(0, 1.15)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
        ax.set_axisbelow(True)

    plt.tight_layout()
    p3 = os.path.join(results_dir, "position_plot3_blocking.png")
    plt.savefig(p3, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot saved] {p3}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}
    total_start = time.time()

    for case_name in ["A", "B"]:
        print(f"\n{'='*60}")
        print(f"Running Case {case_name}  "
              f"(base=player_{CASE_BASE[case_name]}, Random=player_0, "
              f"n_episodes={N_EPISODES})")
        print(f"{'='*60}")
        all_results[case_name] = run_case(case_name, N_EPISODES)

    print(f"\nTotal elapsed: {time.time() - total_start:.1f}s")

    # ── Sanity Check ──────────────────────────────────────────────────────
    print("\n[Sanity Check]")
    for c in ["A", "B"]:
        r = all_results[c]
        rf = r["random_first_rounds"]
        br = r["blocking_events"] / max(rf, 1)
        po = r["preferred_obtained"] / max(rf, 1)
        print(f"  Case {c}: win_rate={np.mean(r['wins']):.3f}, "
              f"avg_vp={np.mean(r['vp_scores']):.1f}, "
              f"random_first_rounds={rf}, "
              f"blocking_rate={br:.3f}, "
              f"preferred_obtained_rate={po:.3f}")

    # ── Save JSON ─────────────────────────────────────────────────────────
    def _conv(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        return obj

    serializable = {}
    for case, res in all_results.items():
        rf = res["random_first_rounds"]
        serializable[case] = {
            "layout":              f"Random(0) | AVA(1) | AVA(2) — base=player_{CASE_BASE[case]}",
            "n_episodes":          N_EPISODES,
            "win_rate":            float(np.mean(res["wins"])),
            "avg_vp":              float(np.mean(res["vp_scores"])),
            "std_vp":              float(np.std(res["vp_scores"])),
            "rank_distribution":   {
                "1st": res["ranks"].count(1),
                "2nd": res["ranks"].count(2),
                "3rd": res["ranks"].count(3),
            },
            "role_picks":             res["role_picks"],
            "random_first_rounds":    rf,
            "blocking_events":        res["blocking_events"],
            "blocking_rate":          res["blocking_events"] / max(rf, 1),
            "preferred_obtained":     res["preferred_obtained"],
            "preferred_obtained_rate": res["preferred_obtained"] / max(rf, 1),
            "vp_scores":              [int(v) for v in res["vp_scores"]],
        }

    json_path = os.path.join(RESULTS_DIR, "position_effect_raw.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=_conv)
    print(f"\n[JSON saved] {json_path}")

    plot_results(all_results, RESULTS_DIR)
    print("\n=== Position Effect Experiment Complete ===")


if __name__ == "__main__":
    main()
