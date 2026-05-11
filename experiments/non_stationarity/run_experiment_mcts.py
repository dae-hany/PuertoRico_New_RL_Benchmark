"""
Non-Stationarity Experiment (MCTS) for Puerto Rico RL Benchmark
================================================================

ActionValueAgent 실험과 동일한 3-Case 구조로 MCTS를 평가한다.
MCTS는 role_doubloons를 명시적으로 참조하지 않고, simulation rollout의
VP 차이로만 역할 가치를 간접적으로 추정한다.

이 실험의 목적:
    1. ActionValueAgent 대비 MCTS의 비정상성 감지 능력 비교
    2. Random rollout 기반 planning이 Doubloon 인센티브를 포착하는지 검증

파라미터:
    N_SIMULATIONS = 30  (계산 비용상 감소)
    N_EPISODES    = 30  per Case
"""

import sys
import os
import copy
import json
import math
import random
import time
import numpy as np

# ─── Project root ─────────────────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from configs.constants import Role

# ─── Re-use plot utilities from ActionValueAgent experiment ───────────────────
from experiments.non_stationarity.run_experiment import (
    ROLES_3P, compute_kl_series, build_heatmap_matrix,
    plot_heatmap, plot_max_doubloons, plot_kl_divergence,
)

# ─── Experiment Configuration ─────────────────────────────────────────────────

N_SIMULATIONS = 30   # MCTS simulation count per decision (vs 1000 in baseline)
N_EPISODES    = 200   # Episodes per Case
NUM_PLAYERS   = 3
MAX_GAME_STEPS = 2000

CASES = {
    "A": 1,   # Standard rule
    "B": 0,   # Stationary baseline
    "C": 5,   # Amplified
}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results", "mcts")

CASE_LABELS = {
    "A": "Case A (doubloon=1, Standard)   [MCTS]",
    "B": "Case B (doubloon=0, Stationary) [MCTS]",
    "C": "Case C (doubloon=5, Amplified)  [MCTS]",
}
CASE_COLORS = {"A": "#4C9BE8", "B": "#6ABF69", "C": "#E8714C"}

# ─── MCTS (Max-N, Open-Loop) ──────────────────────────────────────────────────

class _MaxNNode:
    def __init__(self, action=None, parent=None, num_players=3):
        self.action = action
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value_sums = np.zeros(num_players)

    def get_ucb(self, c_param: float, player_idx: int) -> float:
        if self.visits == 0:
            return float("inf")
        q = self.value_sums[player_idx] / self.visits
        explore = c_param * math.sqrt(math.log(self.parent.visits) / self.visits)
        return q + explore


class MCTSAgent:
    def __init__(self, num_players: int, simulations: int, ucb_c: float = 1.414):
        self.num_players = num_players
        self.simulations = simulations
        self.ucb_c = ucb_c

    def search(self, root_env) -> int:
        root = _MaxNNode(num_players=self.num_players)

        for _ in range(self.simulations):
            node = root
            env_clone = copy.deepcopy(root_env)

            # Determinization: shuffle hidden plantation stack
            if env_clone.game.plantation_stack:
                random.shuffle(env_clone.game.plantation_stack)

            # 1 & 2. Selection + Expansion
            while True:
                obs, _, term, trunc, _ = env_clone.last()
                if term or trunc:
                    break
                mask = obs["action_mask"]
                valid_actions = np.where(mask == 1)[0].tolist()
                if not valid_actions:
                    valid_actions = [15]

                tried = [c.action for c in node.children]
                untried = [a for a in valid_actions if a not in tried]

                if untried:
                    action = random.choice(untried)
                    child = _MaxNNode(action=action, parent=node,
                                     num_players=self.num_players)
                    node.children.append(child)
                    node = child
                    env_clone.step(action)
                    break
                else:
                    valid_children = [c for c in node.children
                                      if c.action in valid_actions]
                    if not valid_children:
                        break
                    p_idx = int(env_clone.agent_selection.split("_")[1])
                    node = max(valid_children,
                               key=lambda c: c.get_ucb(self.ucb_c, p_idx))
                    env_clone.step(node.action)

            # 3. Simulation (random rollout, depth ≤ 50)
            depth = 0
            while True:
                obs, _, term, trunc, _ = env_clone.last()
                if term or trunc or depth >= 50:
                    break
                mask = obs["action_mask"]
                valid = np.where(mask == 1)[0]
                action = random.choice(valid) if len(valid) > 0 else 15
                env_clone.step(action)
                depth += 1

            # 4. Backpropagation
            scores = env_clone.game.get_scores()
            rewards = np.array([vp + tb * 0.0001
                                for vp, tb, _, _, _ in scores])
            while node is not None:
                node.visits += 1
                node.value_sums += rewards
                node = node.parent

        if not root.children:
            return 15
        return max(root.children, key=lambda c: c.visits).action


# ─── Core: Run one Case with MCTS ─────────────────────────────────────────────

def run_case_mcts(case_name: str, doubloon_per_round: int,
                  n_episodes: int) -> dict:
    """
    MCTS 에이전트로 n_episodes 게임을 실행하고 결과를 반환한다.
    """
    env = PuertoRicoEnv(
        num_players=NUM_PLAYERS,
        max_game_steps=MAX_GAME_STEPS,
        random_seed_mode=True,
        doubloon_per_round=doubloon_per_round,
    )
    agent = MCTSAgent(NUM_PLAYERS, N_SIMULATIONS)

    from collections import defaultdict
    agg_by_round = defaultdict(lambda: {r: 0 for r in ROLES_3P})
    max_doubloons = {r: 0 for r in ROLES_3P}
    episode_lengths = []
    total_rounds_per_episode = []

    t_start = time.time()

    for ep in range(n_episodes):
        elapsed = time.time() - t_start
        print(f"  Case {case_name} [MCTS]: episode {ep+1}/{n_episodes}  "
              f"[{elapsed:.1f}s]")

        env.reset()

        for agent_name in env.agent_iter():
            obs, _, termination, truncation, _ = env.last()

            if termination or truncation:
                env.step(None)
                continue

            mask = obs["action_mask"]
            valid_actions = np.where(mask == 1)[0]

            # Snapshot doubloons before role selection
            if len(valid_actions) > 0 and valid_actions[0] <= 7:
                # Check if this is a role-selection step
                # (all valid actions are role indices 0-7)
                if all(a <= 7 for a in valid_actions):
                    for a in valid_actions:
                        role = Role(a)
                        d = env.game.role_doubloons.get(role, 0)
                        if role.name in max_doubloons:
                            max_doubloons[role.name] = max(
                                max_doubloons[role.name], d)

            if len(valid_actions) > 1:
                action = agent.search(env)
            elif len(valid_actions) == 1:
                action = int(valid_actions[0])
            else:
                action = 15

            env.step(action)

        # Collect metrics
        metrics = env.episode_metrics
        by_round = metrics.get("role_selections_by_round", {})
        for rnd, role_counts in by_round.items():
            for rname, cnt in role_counts.items():
                if rname in ROLES_3P:
                    agg_by_round[rnd][rname] += cnt

        total_rounds_per_episode.append(env.game.round_number)
        episode_lengths.append(env._game_step_count)

    print(f"  Case {case_name} [MCTS]: Done. "
          f"Avg rounds/game = {np.mean(total_rounds_per_episode):.1f}, "
          f"Avg steps/game = {np.mean(episode_lengths):.1f}")

    return {
        "role_selections_by_round": {
            str(k): dict(v) for k, v in sorted(agg_by_round.items())
        },
        "max_doubloons_by_role": max_doubloons,
        "episode_lengths": episode_lengths,
        "total_rounds": total_rounds_per_episode,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}
    total_start = time.time()

    for case_name, doubloon_val in CASES.items():
        print(f"\n{'='*60}")
        print(f"Running Case {case_name}  "
              f"(doubloon_per_round={doubloon_val}, "
              f"simulations={N_SIMULATIONS}, episodes={N_EPISODES})")
        print(f"{'='*60}")
        result = run_case_mcts(case_name, doubloon_val, N_EPISODES)
        all_results[case_name] = result

    print(f"\nTotal elapsed: {time.time() - total_start:.1f}s")

    # ── Unit Check ────────────────────────────────────────────────────────────
    print("\n[Unit Check] Case B max_doubloons_by_role (should all be 0):")
    for role, val in all_results["B"]["max_doubloons_by_role"].items():
        status = "✓" if val == 0 else "✗ FAIL"
        print(f"  {role}: {val} {status}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    def _convert(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        return obj

    serializable = {}
    for case, res in all_results.items():
        kl_series = compute_kl_series(
            res["role_selections_by_round"], reference_rounds=[0, 1, 2, 3, 4]
        )
        serializable[case] = {
            "agent": "MCTS",
            "n_simulations": N_SIMULATIONS,
            "doubloon_per_round": CASES[case],
            "n_episodes": N_EPISODES,
            "role_selections_by_round": res["role_selections_by_round"],
            "max_doubloons_by_role": res["max_doubloons_by_role"],
            "avg_rounds_per_game": float(np.mean(res["total_rounds"])),
            "avg_steps_per_game": float(np.mean(res["episode_lengths"])),
            "total_rounds": [int(x) for x in res["total_rounds"]],
            "kl_divergence_series": {str(k): v for k, v in kl_series.items()},
        }

    json_path = os.path.join(RESULTS_DIR, "mcts_non_stationarity_raw.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=_convert)
    print(f"\n[JSON saved] {json_path}")

    # ── Plots (3 separate PNGs, white mode) ──────────────────────────────────
    # Override CASE_LABELS for MCTS-specific titles
    import experiments.non_stationarity.run_experiment as base_exp
    _orig_labels = base_exp.CASE_LABELS.copy()
    base_exp.CASE_LABELS.update(CASE_LABELS)

    plot_heatmap(all_results,
                 os.path.join(RESULTS_DIR, "mcts_plot_heatmap.png"))
    plot_max_doubloons(all_results,
                       os.path.join(RESULTS_DIR, "mcts_plot_max_doubloons.png"))
    plot_kl_divergence(all_results,
                       os.path.join(RESULTS_DIR, "mcts_plot_kl_divergence.png"))

    # Restore original labels
    base_exp.CASE_LABELS.update(_orig_labels)

    print("\n=== MCTS Experiment Complete ===")


if __name__ == "__main__":
    main()
