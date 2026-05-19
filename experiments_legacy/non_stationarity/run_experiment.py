"""
Non-Stationarity Experiment for Puerto Rico RL Benchmark
=========================================================

목적:
    Doubloon 누적 메커니즘이 역할 선택 분포의 시간적 비정상성(Non-stationarity)을
    유발함을 실험적으로 증명한다.

증명 구조:
    - Case B (doubloon=0): Stationary baseline — 라운드별 역할 선택 분포가 안정적
    - Case A (doubloon=1): 기본 규칙 — 분포가 라운드에 따라 변화
    - Case C (doubloon=5): 극단적 — 분포 변화가 최대화

메트릭:
    1. 역할 선택 비율 (라운드별)      → 히트맵
    2. 역할 위 최대 Doubloon 누적값   → 막대 그래프
    3. KL-Divergence (초반 vs 후반)  → 라인 차트
"""

import sys
import os
import json
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict
from scipy.special import kl_div

# ─── Project root ────────────────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from agents.action_value_agent import ActionValueAgent
from configs.constants import Role

# ─── Experiment Configuration ────────────────────────────────────────────────

N_EPISODES = 1000
NUM_PLAYERS = 3
MAX_GAME_STEPS = 2000

CASES = {
    "A": 1,  # 기본 규칙
    "B": 0,  # Doubloon 추가 없음 (Stationary baseline)
    "C": 5,  # 극단적 Doubloon 추가
}

# 3인 플레이에서 사용되는 역할 목록
ROLES_3P = [r.name for r in [
    Role.SETTLER, Role.MAYOR, Role.BUILDER,
    Role.CRAFTSMAN, Role.TRADER, Role.CAPTAIN
]]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

# ─── Helper: KL Divergence (distribution P vs Q) ─────────────────────────────

def kl_divergence_symmetric(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
    """
    Symmetric KL divergence (Jensen-Shannon-like):
        0.5 * KL(P||Q) + 0.5 * KL(Q||P)
    두 분포를 비교할 때 방향성 문제를 없애기 위해 symmetric 사용.
    """
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(0.5 * np.sum(kl_div(p, q)) + 0.5 * np.sum(kl_div(q, p)))


# ─── Core: Run one Case ───────────────────────────────────────────────────────

def run_case(case_name: str, doubloon_per_round: int, n_episodes: int,
             use_role_doubloon_value: bool = True) -> dict:
    """
    주어진 Case에 대해 n_episodes 게임을 실행하고 결과를 반환한다.

    Args:
        use_role_doubloon_value: False이면 ActionValueAgent가 role 카드 위의
            doubloon 누적량을 가치 계산에 포함하지 않는다 (ablation 조건).

    Returns:
        {
            "role_selections_by_round": {round_num: {role_name: total_count}},
            "max_doubloons_by_role":    {role_name: max_doubloon_ever_seen},
            "episode_lengths":          [int, ...],
            "total_rounds":             [int, ...],
        }
    """
    env = PuertoRicoEnv(
        num_players=NUM_PLAYERS,
        max_game_steps=MAX_GAME_STEPS,
        random_seed_mode=True,
        doubloon_per_round=doubloon_per_round,
    )

    # 3명의 ActionValueAgent 준비
    agents = [
        ActionValueAgent(use_role_doubloon_value=use_role_doubloon_value)
        for _ in range(NUM_PLAYERS)
    ]
    for agent in agents:
        agent.set_env(env)
        agent.eval()

    # 누적 데이터 구조
    agg_by_round: dict[int, dict[str, int]] = defaultdict(lambda: {r: 0 for r in ROLES_3P})
    max_doubloons: dict[str, int] = {r: 0 for r in ROLES_3P}
    episode_lengths = []
    total_rounds_per_episode = []

    t_start = time.time()

    for ep in range(n_episodes):
        if (ep + 1) % 100 == 0:
            elapsed = time.time() - t_start
            print(f"  Case {case_name}: {ep+1}/{n_episodes} episodes "
                  f"[{elapsed:.1f}s elapsed]")

        env.reset()

        import torch
        while env.agents:
            current_agent_str = env.agent_selection
            player_idx = env.agent_name_mapping[current_agent_str]

            obs = env.observe(current_agent_str)

            if env.terminations.get(current_agent_str, False) or \
               env.truncations.get(current_agent_str, False):
                env.step(None)
                continue

            mask = obs["action_mask"]
            mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            obs_t = torch.zeros(1, 1)  # ActionValueAgent는 obs_t 미사용

            action_t, _, _, _ = agents[player_idx].get_action_and_value(obs_t, mask_t)
            action = int(action_t.item())

            # Doubloon 상태 스냅샷 (역할 선택 직전)
            if 0 <= action <= 7:
                role = Role(action)
                role_name = role.name
                doubloon_on_role = env.game.role_doubloons.get(role, 0)
                if role_name in max_doubloons:
                    max_doubloons[role_name] = max(
                        max_doubloons[role_name], doubloon_on_role
                    )

            env.step(action)

        # 에피소드 종료 후 메트릭 수집
        metrics = env.episode_metrics
        by_round = metrics.get("role_selections_by_round", {})
        for rnd, role_counts in by_round.items():
            for rname, cnt in role_counts.items():
                if rname in ROLES_3P:
                    agg_by_round[rnd][rname] += cnt

        total_rounds_per_episode.append(env.game.round_number)
        episode_lengths.append(env._game_step_count)

    print(f"  Case {case_name}: Done. Avg rounds/game = "
          f"{np.mean(total_rounds_per_episode):.1f}, "
          f"Avg steps/game = {np.mean(episode_lengths):.1f}")

    return {
        "role_selections_by_round": {
            str(k): dict(v) for k, v in sorted(agg_by_round.items())
        },
        "max_doubloons_by_role": max_doubloons,
        "episode_lengths": episode_lengths,
        "total_rounds": total_rounds_per_episode,
    }

# ─── Analysis: KL Divergence across rounds ────────────────────────────────────

def compute_kl_series(role_selections_by_round: dict, reference_rounds: list[int]) -> dict:
    """
    각 라운드의 역할 선택 분포를 reference_rounds의 평균 분포와 비교하는
    symmetric KL-Divergence 시리즈를 계산한다.

    Args:
        role_selections_by_round: {round_str: {role_name: count}}
        reference_rounds:         비교 기준 라운드 번호 목록 (e.g., [0, 1, 2, 3, 4])

    Returns:
        {round_num: kl_value}
    """
    # 기준 분포 (reference_rounds 합산 후 정규화)
    ref_counts = np.zeros(len(ROLES_3P))
    for rnd in reference_rounds:
        rnd_data = role_selections_by_round.get(str(rnd), {})
        for i, rname in enumerate(ROLES_3P):
            ref_counts[i] += rnd_data.get(rname, 0)

    kl_series = {}
    all_rounds = sorted(int(k) for k in role_selections_by_round.keys())

    for rnd in all_rounds:
        rnd_data = role_selections_by_round.get(str(rnd), {})
        counts = np.array([rnd_data.get(rname, 0) for rname in ROLES_3P], dtype=float)
        if counts.sum() == 0:
            continue
        kl_series[rnd] = kl_divergence_symmetric(counts, ref_counts)

    return kl_series


# ─── Visualization ────────────────────────────────────────────────────────────

CASE_LABELS = {
    "A": "Case A (doubloon=1, Standard)",
    "B": "Case B (doubloon=0, Stationary Baseline)",
    "C": "Case C (doubloon=5, Amplified)",
}
CASE_COLORS = {"A": "#4C9BE8", "B": "#6ABF69", "C": "#E8714C"}


def build_heatmap_matrix(role_selections_by_round: dict, max_round: int) -> np.ndarray:
    """
    역할 × 라운드 행렬 구성. 각 셀 = 해당 라운드의 총 역할 선택 횟수 중 비율.
    """
    n_roles = len(ROLES_3P)
    mat = np.zeros((n_roles, max_round + 1))
    for rnd_str, role_counts in role_selections_by_round.items():
        rnd = int(rnd_str)
        if rnd > max_round:
            continue
        total = sum(role_counts.get(r, 0) for r in ROLES_3P)
        if total == 0:
            continue
        for i, rname in enumerate(ROLES_3P):
            mat[i, rnd] = role_counts.get(rname, 0) / total
    return mat


def plot_heatmap(all_results: dict, save_path: str):
    """Plot 1: Role x Round selection ratio heatmap for Cases A, B, C."""
    def get_cutoff(res):
        total_rounds = res["total_rounds"]
        return int(np.percentile(total_rounds, 95)) if total_rounds else 20

    cutoffs = {case: get_cutoff(res) for case, res in all_results.items()}
    global_cutoff = max(cutoffs.values())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Role Selection Ratio per Round  (ActionValueAgent, 1,000 games, 3P)\n"
        "Each cell = fraction of total role-picks in that round assigned to that role",
        fontsize=13, fontweight="bold", color="#111111", y=1.02
    )

    for ax, case in zip(axes, ["A", "B", "C"]):
        res = all_results[case]
        cutoff = cutoffs[case]
        mat = build_heatmap_matrix(res["role_selections_by_round"], cutoff)

        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd",
                       vmin=0.0, vmax=0.7, interpolation="nearest")
        ax.set_title(CASE_LABELS[case], fontsize=11, fontweight="bold",
                     color="#111111", pad=8)
        ax.set_yticks(range(len(ROLES_3P)))
        ax.set_yticklabels(ROLES_3P, fontsize=9, color="#222")
        ax.set_xlabel("Round", fontsize=9, color="#222")
        ax.set_ylabel("Role", fontsize=9, color="#222")
        ax.tick_params(colors="#333", labelsize=8)
        ax.set_facecolor("#FAFAFA")
        for spine in ax.spines.values():
            spine.set_edgecolor("#CCCCCC")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Selection Ratio", fontsize=8, color="#333")
        cbar.ax.tick_params(labelsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[Plot saved] {save_path}")
    plt.close(fig)


def plot_max_doubloons(all_results: dict, save_path: str):
    """Plot 2: Maximum Doubloon accumulation per role, grouped by Case."""
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8F8F8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")

    x = np.arange(len(ROLES_3P))
    bar_width = 0.25
    offsets = {"A": -bar_width, "B": 0.0, "C": bar_width}

    for case, offset in offsets.items():
        res = all_results[case]
        max_d = [res["max_doubloons_by_role"].get(r, 0) for r in ROLES_3P]
        bars = ax.bar(x + offset, max_d, bar_width,
                      label=CASE_LABELS[case],
                      color=CASE_COLORS[case], alpha=0.88, edgecolor="white")
        for bar, val in zip(bars, max_d):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.08,
                        str(val), ha="center", va="bottom",
                        fontsize=8, fontweight="bold", color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels(ROLES_3P, fontsize=10, color="#222")
    ax.set_ylabel("Max Doubloons Accumulated on Role Card", fontsize=10, color="#222")
    ax.set_title(
        "Maximum Doubloon Accumulation per Role  (ActionValueAgent, 1,000 games, 3P)\n"
        "Higher max = role ignored for more consecutive rounds = stronger non-stationarity signal",
        fontsize=12, fontweight="bold", color="#111", pad=10
    )
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#CCC")
    ax.tick_params(colors="#333", labelsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[Plot saved] {save_path}")
    plt.close(fig)


def plot_kl_divergence(all_results: dict, save_path: str,
                       reference_rounds: list = None):
    """Plot 3: Symmetric KL-divergence vs. early-round distribution per round."""
    if reference_rounds is None:
        reference_rounds = [0, 1, 2, 3, 4]

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8F8F8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")

    for case in ["A", "B", "C"]:
        res = all_results[case]
        kl_series = compute_kl_series(res["role_selections_by_round"], reference_rounds)
        rounds_sorted = sorted(kl_series.keys())
        kl_values = [kl_series[r] for r in rounds_sorted]
        ax.plot(rounds_sorted, kl_values,
                label=CASE_LABELS[case],
                color=CASE_COLORS[case],
                linewidth=2.2, marker="o", markersize=4, alpha=0.90)

    # Reference window shading
    ax.axvspan(reference_rounds[0] - 0.5, reference_rounds[-1] + 0.5,
               alpha=0.10, color="#888888", label="Reference window (rounds 0-4)")
    for r in reference_rounds:
        ax.axvline(x=r, color="#AAAAAA", linewidth=0.7, linestyle="--", alpha=0.6)

    ax.set_xlabel("Round", fontsize=10, color="#222")
    ax.set_ylabel("Symmetric KL-Divergence\nvs. Early-Round Distribution (rounds 0-4)",
                  fontsize=10, color="#222")
    ax.set_title(
        "Temporal Shift of Role Selection Distribution — Symmetric KL-Divergence  (1,000 games, 3P)\n"
        "Case B (stationary) should show low KL; Case A/C diverge more as Doubloons accumulate",
        fontsize=12, fontweight="bold", color="#111", pad=10
    )
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#CCC")
    ax.tick_params(colors="#333", labelsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCC")
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[Plot saved] {save_path}")
    plt.close(fig)


def plot_results(all_results: dict, save_path: str, plot_suffix: str = ""):
    """Compatibility wrapper: saves all three plots to the results directory.

    Args:
        plot_suffix: 파일명 suffix (ablation 모드 시 '_no_role_doubloon').
                     기존 결과 파일을 덮어쓰지 않기 위해 사용.
    """
    results_dir = os.path.dirname(save_path)
    plot_heatmap(all_results,     os.path.join(results_dir, f"plot_heatmap{plot_suffix}.png"))
    plot_max_doubloons(all_results, os.path.join(results_dir, f"plot_max_doubloons{plot_suffix}.png"))
    plot_kl_divergence(all_results, os.path.join(results_dir, f"plot_kl_divergence{plot_suffix}.png"))





# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Non-Stationarity Experiment for Puerto Rico RL Benchmark"
    )
    parser.add_argument(
        "--no-role-doubloon-value",
        action="store_true",
        default=False,
        help=(
            "Ablation 모드: ActionValueAgent가 role 카드 위의 "
            "doubloon 누적량을 가치 계산에서 제외한다. "
            "결과는 non_stationarity_no_role_doubloon_raw.json으로 저장된다."
        ),
    )
    args = parser.parse_args()
    use_role_doubloon_value = not args.no_role_doubloon_value

    # 출력 파일명: ablation 모드일 때 별도 파일에 저장 (기존 결과 보존)
    if use_role_doubloon_value:
        json_filename  = "non_stationarity_raw.json"
        plot_suffix    = ""  # 기존 플롯 파일명 그대로
    else:
        json_filename  = "non_stationarity_no_role_doubloon_raw.json"
        plot_suffix    = "_no_role_doubloon"

    print(f"[Mode] use_role_doubloon_value = {use_role_doubloon_value}")
    print(f"[Output JSON] {json_filename}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}
    total_start = time.time()

    for case_name, doubloon_val in CASES.items():
        print(f"\n{'='*60}")
        print(f"Running Case {case_name} (doubloon_per_round={doubloon_val})")
        print(f"{'='*60}")
        result = run_case(
            case_name, doubloon_val, N_EPISODES,
            use_role_doubloon_value=use_role_doubloon_value,
        )
        all_results[case_name] = result

    print(f"\nTotal elapsed: {time.time() - total_start:.1f}s")

    # ── Unit Check ──────────────────────────────────────────────────────────
    print("\n[Unit Check] Case B max_doubloons_by_role (should all be 0):")
    for role, val in all_results["B"]["max_doubloons_by_role"].items():
        status = "✓" if val == 0 else "✗ FAIL"
        print(f"  {role}: {val} {status}")

    # ── Sanity Check ────────────────────────────────────────────────────────
    print("\n[Sanity Check] Case A avg rounds per game:")
    avg_rounds_a = np.mean(all_results["A"]["total_rounds"])
    print(f"  {avg_rounds_a:.1f} rounds/game")

    # ── Save JSON ────────────────────────────────────────────────────────────
    json_path = os.path.join(RESULTS_DIR, json_filename)
    # numpy types를 JSON 직렬화 가능하게 변환
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable = {}
    for case, res in all_results.items():
        serializable[case] = {
            "doubloon_per_round": CASES[case],
            "n_episodes": N_EPISODES,
            "role_selections_by_round": res["role_selections_by_round"],
            "max_doubloons_by_role": res["max_doubloons_by_role"],
            "avg_rounds_per_game": float(np.mean(res["total_rounds"])),
            "avg_steps_per_game": float(np.mean(res["episode_lengths"])),
            "total_rounds": [int(x) for x in res["total_rounds"]],
        }
        # KL series 저장
        kl_series = compute_kl_series(
            res["role_selections_by_round"], reference_rounds=[0, 1, 2, 3, 4]
        )
        serializable[case]["kl_divergence_series"] = {
            str(k): v for k, v in kl_series.items()
        }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=convert)
    print(f"\n[JSON saved] {json_path}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    plot_path = os.path.join(
        RESULTS_DIR, f"non_stationarity{plot_suffix}_plots.png"
    )
    plot_results(all_results, plot_path, plot_suffix=plot_suffix)

    print("\n=== Experiment Complete ===")


if __name__ == "__main__":
    main()
