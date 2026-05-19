"""
IS-MCTS (Information Set Monte Carlo Tree Search) Agent for Puerto Rico.

푸에르토리코의 유일한 숨겨진 정보(앞면 아래 농장 스택)를 처리하기 위해
각 시뮬레이션마다 농장 스택을 무작위로 재배열(결정화)한 후 표준 MCTS를 실행합니다.
"""

import copy
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from agents.action_value_agent import ActionValueAgent


class MCTSNode:
    """
    MCTS 트리의 단일 노드.

    Attributes:
        visit_count: 이 노드가 방문된 횟수
        win_counts:  플레이어 인덱스 → 누적 승리 횟수
        children:    행동 → 자식 MCTSNode
        parent:      부모 노드 (루트는 None)
        action_taken: 부모에서 이 노드로 내려오는 데 쓰인 행동
    """

    __slots__ = ("parent", "action_taken", "visit_count", "win_counts", "children")

    def __init__(
        self,
        parent: Optional["MCTSNode"] = None,
        action_taken: Optional[int] = None,
    ) -> None:
        self.parent = parent
        self.action_taken = action_taken
        self.visit_count: int = 0
        self.win_counts: Dict[int, float] = {}
        self.children: Dict[int, "MCTSNode"] = {}

    def ucb1_score(self, player_idx: int, n_players: int, C: float) -> float:
        """
        UCB1 점수 계산.

        score = win_rate + C * sqrt(ln(parent.visits) / visits)
        미방문 노드는 inf 반환하여 반드시 탐색되도록 함.
        """
        if self.visit_count == 0:
            return float("inf")
        if self.parent is None or self.parent.visit_count == 0:
            return float("inf")
        win_rate = self._laplace_win_prob(player_idx, n_players)
        exploration = C * math.sqrt(math.log(self.parent.visit_count) / self.visit_count)
        return win_rate + exploration

    def _laplace_win_prob(self, player_idx: int, n_players: int) -> float:
        """
        라플라스 스무딩 적용 승률.

        V̂(s, j) = (win_count[j] + 1) / (visit_count + n_players)
        """
        wins = self.win_counts.get(player_idx, 0.0)
        return (wins + 1.0) / (self.visit_count + n_players)


class ISMCTSAgent:
    """
    IS-MCTS 에이전트.

    각 행동 평가 시:
      1) 남은 농장 스택을 K번 무작위로 섞어 K개의 결정화 상태 생성
      2) 각 결정화에서 MCTS 시뮬레이션 실행 (롤아웃: ActionValueAgent 사용)
      3) 통합 승률로 최선의 행동 선택

    ActionValueAgent와 동일한 set_env / get_action_and_value 인터페이스 구현.
    """

    def __init__(
        self,
        num_simulations: int = 100,
        num_determinizations: int = 5,
        max_rollout_steps: int = 1500,
        exploration_constant: float = 1.41,
    ) -> None:
        """
        Args:
            num_simulations:       행동 평가당 총 MCTS 롤아웃 횟수
            num_determinizations:  농장 스택 샘플 수 (결정화 수)
            max_rollout_steps:     롤아웃 안전 상한 (환경 max_game_steps와 일치)
            exploration_constant:  UCB1 탐색 상수 C = sqrt(2) ≈ 1.41
        """
        self.num_simulations = num_simulations
        self.num_determinizations = num_determinizations
        self.max_rollout_steps = max_rollout_steps
        self.C = exploration_constant
        self._env = None

        # 마지막 호출에서 계산된 전체 플레이어 승률 (테스트 검증용)
        self._last_win_probs: Dict[int, float] = {}

    def set_env(self, env) -> None:
        """환경 참조 저장 (ActionValueAgent 인터페이스 호환)."""
        self._env = env

    def get_action_and_value(
        self,
        obs_t,
        mask_t,
        obs_dict=None,
        player_idx: Optional[int] = None,
        **kwargs,
    ) -> Tuple[int, float]:
        """
        IS-MCTS로 최선의 행동과 현재 플레이어의 승률 추정값 반환.

        Args:
            obs_t:       관측 텐서 (미사용 – 환경에서 직접 상태 접근)
            mask_t:      행동 마스크 텐서 shape (1, 200) 또는 (200,)
            obs_dict:    관측 딕셔너리 (미사용)
            player_idx:  플레이어 인덱스 (None이면 현재 플레이어 사용)

        Returns:
            (action, value):
                action – 선택된 행동 인덱스 (int)
                value  – 현재 플레이어의 승률 추정값 [0.0, 1.0]
        """
        if self._env is None:
            raise RuntimeError("set_env()를 먼저 호출하세요.")

        env = self._env
        n_players = env.num_players
        current_player = (
            player_idx if player_idx is not None else env.game.current_player_idx
        )

        # 유효 행동 추출
        if hasattr(mask_t, "cpu"):
            mask_np = mask_t.cpu().numpy().flatten()
        else:
            mask_np = np.array(mask_t).flatten()
        valid_actions = [int(a) for a in np.where(mask_np == 1)[0]]

        if len(valid_actions) == 0:
            self._last_win_probs = {i: 1.0 / n_players for i in range(n_players)}
            return 15, 1.0 / n_players

        if len(valid_actions) == 1:
            self._last_win_probs = {i: 1.0 / n_players for i in range(n_players)}
            return valid_actions[0], 1.0 / n_players

        # K개 결정화 생성 (농장 스택만 섞음)
        determinizations = self._generate_determinizations(env, self.num_determinizations)

        # 공유 MCTS 루트 노드
        root = MCTSNode()

        # num_simulations번 MCTS 시뮬레이션
        for sim_idx in range(self.num_simulations):
            # 결정화 라운드-로빈 선택 후 독립 복사본 생성
            det_idx = sim_idx % self.num_determinizations
            sim_env = copy.deepcopy(determinizations[det_idx])

            # 1. 선택 + 확장
            _leaf, path = self._select_and_expand(root, sim_env, n_players)

            # 2. 롤아웃
            result = self._rollout(sim_env, n_players)

            # 3. 역전파
            self._backpropagate(path, result)

        # 최선의 행동 및 승률 계산
        best_action = self._best_action(root, current_player, n_players)

        # 전체 플레이어 승률 저장 (테스트 검증 및 RSAA 측정용)
        for i in range(n_players):
            self._last_win_probs[i] = root._laplace_win_prob(i, n_players)

        value = (
            root.children[best_action]._laplace_win_prob(current_player, n_players)
            if best_action in root.children
            else 1.0 / n_players
        )
        return int(best_action), float(value)

    # ──────────────────────────────────────────────────────────────────────────
    # 내부 메서드
    # ──────────────────────────────────────────────────────────────────────────

    def _generate_determinizations(self, env, k: int) -> List:
        """
        K개의 결정화된 환경 복사본 생성.

        농장 스택만 무작위로 섞고 나머지 게임 상태는 동일하게 유지.
        (농장 스택이 푸에르토리코의 유일한 숨겨진 정보)
        """
        dets = []
        for _ in range(k):
            det = copy.deepcopy(env)
            random.shuffle(det.game.plantation_stack)
            dets.append(det)
        return dets

    def _select_and_expand(
        self,
        root: MCTSNode,
        sim_env,
        n_players: int,
    ) -> Tuple[MCTSNode, List[MCTSNode]]:
        """
        UCB1으로 트리를 내려가다가 미방문 자식을 하나 확장.

        IS-MCTS 특성상 결정화마다 유효 행동 집합이 다를 수 있으므로
        각 스텝에서 현재 sim_env의 마스크를 기준으로 판단함.

        Returns:
            (leaf_node, path): 리프 노드와 루트부터의 노드 경로
        """
        path = [root]
        node = root

        while True:
            if all(sim_env.terminations.values()):
                break

            # 현재 결정화 상태에서의 유효 행동
            mask = sim_env.valid_action_mask()
            cur_valid = [int(a) for a in np.where(mask == 1)[0]]
            if not cur_valid:
                break

            # 미방문: 유효 행동 중 트리에 없는 것
            unvisited = [a for a in cur_valid if a not in node.children]

            if unvisited:
                # 확장: 무작위로 미방문 행동 선택
                action = random.choice(unvisited)
                child = MCTSNode(parent=node, action_taken=action)
                node.children[action] = child
                sim_env.step(action)
                path.append(child)
                node = child
                break
            else:
                # 유효하면서 트리에 있는 자식만 UCB1으로 선택
                valid_children = {
                    a: node.children[a] for a in cur_valid if a in node.children
                }
                if not valid_children:
                    break

                cp = sim_env.game.current_player_idx
                best_a = max(
                    valid_children,
                    key=lambda a: valid_children[a].ucb1_score(cp, n_players, self.C),
                )
                sim_env.step(best_a)
                node = valid_children[best_a]
                path.append(node)

        return node, path

    def _rollout(self, sim_env, n_players: int) -> Dict[int, float]:
        """
        ActionValueAgent를 사용해 게임 종료까지 완전 시뮬레이션.

        명세 조건: 가치 함수 조기 종료 없음, 반드시 게임 종료까지 진행.
        안전 상한: max_rollout_steps 스텝 내에 종료되지 않으면 VP 기반 추정.

        Returns:
            {player_idx: 1.0(승) or 0.0(패)} – 무승부 시 동점자 모두 1.0
        """
        if all(sim_env.terminations.values()):
            return self._extract_result(sim_env, n_players)

        rollout_agent = ActionValueAgent()
        rollout_agent.set_env(sim_env)

        for _ in range(self.max_rollout_steps):
            if all(sim_env.terminations.values()):
                break

            agent_name = sim_env.agent_selection
            term = sim_env.terminations.get(agent_name, False)
            trunc = sim_env.truncations.get(agent_name, False)

            if term or trunc:
                # PettingZoo AEC 관례: 종료된 에이전트는 None 스텝
                sim_env.step(None)
                continue

            obs = sim_env.observe(agent_name)
            mask = obs["action_mask"]
            mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            obs_t = torch.zeros(1)

            action_result = rollout_agent.get_action_and_value(obs_t, mask_t)
            action_t = action_result[0]
            action = int(action_t.item()) if hasattr(action_t, "item") else int(action_t)
            sim_env.step(action)

        return self._extract_result(sim_env, n_players)

    def _extract_result(self, sim_env, n_players: int) -> Dict[int, float]:
        """
        게임 종료 후 각 플레이어의 승리 여부 추출.

        정상 종료 시 rewards(+1.0=승, -1.0=패) 사용.
        안전 상한 도달로 미종료 시 현재 VP+타이브레이커 기준으로 폴백 추정.

        동점 처리: 분수 승률(1/동점자수) 사용 → 각 시뮬레이션의 승리 합 = 1.0
        이를 통해 라플라스 스무딩 적용 후 전체 승률 합 = 1.0 보장.

        Returns:
            {player_idx: float}  (합계 = 1.0)
        """
        if all(sim_env.terminations.values()):
            # rewards > 0인 플레이어가 승자 (PuertoRicoEnv: 승=+1, 패=-1)
            winners = [
                i for i in range(n_players)
                if sim_env.rewards.get(f"player_{i}", 0.0) > 0
            ]
            if not winners:
                # 보상이 없는 경우 (예외 상황) → 균등 분배
                return {i: 1.0 / n_players for i in range(n_players)}
            win_val = 1.0 / len(winners)
            return {i: (win_val if i in winners else 0.0) for i in range(n_players)}

        # 폴백: 현재 VP + 타이브레이커 기준 추정 (미종료 안전 처리)
        try:
            scores = sim_env.game.get_scores()
            # scores[i] = (total_vp, tie_breaker, ...)
            best = max((scores[i][0], scores[i][1]) for i in range(n_players))
            winners = [
                i for i in range(n_players)
                if (scores[i][0], scores[i][1]) == best
            ]
            win_val = 1.0 / len(winners)
            return {i: (win_val if i in winners else 0.0) for i in range(n_players)}
        except Exception:
            return {i: 1.0 / n_players for i in range(n_players)}

    def _backpropagate(
        self, path: List[MCTSNode], result: Dict[int, float]
    ) -> None:
        """경로의 모든 노드에 방문 횟수와 승리 카운트를 역전파."""
        for node in path:
            node.visit_count += 1
            for p_idx, win_val in result.items():
                node.win_counts[p_idx] = node.win_counts.get(p_idx, 0.0) + win_val

    def _best_action(
        self, root: MCTSNode, player_idx: int, n_players: int
    ) -> int:
        """
        루트 자식 중 현재 플레이어의 승률이 가장 높은 행동 반환.

        방문되지 않은 자식이 있는 경우 라플라스 스무딩으로 균등 처리됨.
        """
        if not root.children:
            return 15  # 폴백: Pass

        return max(
            root.children,
            key=lambda a: root.children[a]._laplace_win_prob(player_idx, n_players),
        )
