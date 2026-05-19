"""
IS-MCTS 에이전트 단위 테스트.

테스트 1: 에이전트가 action_mask 내 유효한 행동을 반환하는지 검증
테스트 2: 3명 플레이어의 승률 합계가 약 1.0인지 검증
테스트 3: 기본 파라미터로 수행 시간이 30초 미만인지 검증
"""

import time
import unittest

import numpy as np
import torch

from agents.is_mcts_agent import ISMCTSAgent
from env.pr_env import PuertoRicoEnv


def _make_env_and_obs():
    """테스트용 환경 초기화 및 첫 유효 관측 반환."""
    env = PuertoRicoEnv(num_players=3, random_seed_mode=False, fixed_seed=42)
    env.reset()

    # 현재 에이전트의 관측 획득
    agent_name = env.agent_selection
    obs = env.observe(agent_name)
    mask = obs["action_mask"]
    mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
    obs_t = torch.zeros(1)
    player_idx = env.agent_name_mapping[agent_name]

    return env, obs_t, mask_t, player_idx


class TestISMCTSValidAction(unittest.TestCase):
    """테스트 1: 에이전트가 유효한 행동(action_mask 내)을 반환하는지 검증."""

    def test_returns_valid_action(self):
        env, obs_t, mask_t, player_idx = _make_env_and_obs()

        # 빠른 테스트를 위해 파라미터 축소
        agent = ISMCTSAgent(
            num_simulations=10,
            num_determinizations=2,
            max_rollout_steps=200,
        )
        agent.set_env(env)

        action, value = agent.get_action_and_value(
            obs_t, mask_t, player_idx=player_idx
        )

        mask_np = mask_t.cpu().numpy().flatten()
        self.assertEqual(
            mask_np[action],
            1,
            f"반환된 행동 {action}이 유효하지 않습니다 (mask={mask_np[action]}).",
        )
        self.assertIsInstance(action, int)
        self.assertIsInstance(value, float)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)


class TestISMCTSWinProbSum(unittest.TestCase):
    """테스트 2: 3명 플레이어의 승률 합계가 약 1.0 (± 0.15)인지 검증."""

    def test_win_probs_sum_to_one(self):
        env, obs_t, mask_t, player_idx = _make_env_and_obs()
        n_players = env.num_players

        agent = ISMCTSAgent(
            num_simulations=20,
            num_determinizations=3,
            max_rollout_steps=300,
        )
        agent.set_env(env)
        agent.get_action_and_value(obs_t, mask_t, player_idx=player_idx)

        # _last_win_probs에 전체 플레이어 승률 저장됨
        self.assertEqual(
            len(agent._last_win_probs),
            n_players,
            f"승률 딕셔너리에 {n_players}개 항목이 있어야 합니다.",
        )

        total = sum(agent._last_win_probs.values())
        self.assertAlmostEqual(
            total,
            1.0,
            delta=0.15,
            msg=f"승률 합계 {total:.4f}가 1.0에서 벗어났습니다.",
        )

        for i in range(n_players):
            self.assertIn(i, agent._last_win_probs)
            prob = agent._last_win_probs[i]
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)


class TestISMCTSTiming(unittest.TestCase):
    """테스트 3: 기본 파라미터(100 sims, 5 dets)로 한 수 계산이 30초 미만인지 검증."""

    def test_move_time_under_30_seconds(self):
        env, obs_t, mask_t, player_idx = _make_env_and_obs()

        agent = ISMCTSAgent(
            num_simulations=100,
            num_determinizations=5,
            max_rollout_steps=1500,
        )
        agent.set_env(env)

        start = time.time()
        action, value = agent.get_action_and_value(
            obs_t, mask_t, player_idx=player_idx
        )
        elapsed = time.time() - start

        print(f"\n[IS-MCTS 기본 파라미터] 1수 소요 시간: {elapsed:.2f}초")
        self.assertLess(
            elapsed,
            30.0,
            f"1수 소요 시간 {elapsed:.2f}초가 30초 상한을 초과했습니다.",
        )

        # 유효 행동인지도 재확인
        mask_np = mask_t.cpu().numpy().flatten()
        self.assertEqual(mask_np[action], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
