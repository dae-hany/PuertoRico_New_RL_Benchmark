"""
RSAA (Role Selection Advantage Asymmetry) 데이터 수집 파이프라인.

RSAA는 푸에르토리코의 역할 선택 메커니즘이 선택자에게 유리한 구조적 비대칭성을
IS-MCTS 승률 추정치를 이용해 정량화합니다.

정의:
    Gain_sel(r, t)  = E[V̂(s', i)  - V̂(s, i)]                  # 선택자 이득
    Gain_pas(r, t)  = E[mean_{j≠i}(V̂(s', j) - V̂(s, j))]      # 비선택자 평균 이득
    RSAA(r, t)      = Gain_sel(r, t) - Gain_pas(r, t)

여기서:
    s  = 역할 선택 직후 상태 (역할 카드 공개, 실행 전)
    s' = 역할 실행 완료 후 상태 (Phase가 END_ROUND로 복귀 또는 게임 종료)
"""

import copy
import json
import logging
import multiprocessing
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from agents.action_value_agent import ActionValueAgent
from agents.is_mcts_agent import ISMCTSAgent
from configs.constants import (
    BuildingType,
    Phase,
    Role,
    COLONIST_SUPPLY_SETUP,
    VP_CHIPS_SETUP,
)
from env.pr_env import PuertoRicoEnv

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 상수
# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path("results/rsaa")

NUM_PLAYERS = 3
INITIAL_VP = VP_CHIPS_SETUP[NUM_PLAYERS]          # 75
INITIAL_COLONISTS = COLONIST_SUPPLY_SETUP[NUM_PLAYERS]  # 55
MAX_BUILDINGS = 12

ISMCTS_SIMULATIONS = 100
ISMCTS_DETERMINIZATIONS = 5
VALIDATION_TOLERANCE = 0.05

# 3인 게임에서 유효한 역할 인덱스 (Prospector 제외)
VALID_ROLE_ACTIONS = set(range(6))

ROLE_NAMES: Dict[int, str] = {
    0: "Settler",
    1: "Mayor",
    2: "Builder",
    3: "Craftsman",
    4: "Trader",
    5: "Captain",
}


# ─────────────────────────────────────────────────────────────────────────────
# 유틸리티 함수
# ─────────────────────────────────────────────────────────────────────────────


def compute_progress(env: PuertoRicoEnv) -> float:
    """
    현재 게임 상태의 진행도를 계산합니다.

    progress(t) = max(
        VP_chips_used / 75,
        max_i(buildings_built_i) / 12,
        colonists_used / 55
    )

    Args:
        env: 진행도를 계산할 환경 인스턴스

    Returns:
        0.0 ~ 1.0 범위의 진행도 값
    """
    game = env.game
    vp_prog = max(0.0, (INITIAL_VP - game.vp_chips)) / INITIAL_VP

    max_city = max(
        sum(
            1
            for b in p.city_board
            if b.building_type
            not in (BuildingType.EMPTY, BuildingType.OCCUPIED_SPACE)
        )
        for p in game.players
    )
    city_prog = max_city / MAX_BUILDINGS

    col_prog = max(0.0, (INITIAL_COLONISTS - game.colonists_supply)) / INITIAL_COLONISTS

    return float(min(1.0, max(vp_prog, city_prog, col_prog)))


def classify_phase(progress: float, thresholds: Dict[str, float]) -> str:
    """
    진행도 값을 게임 페이즈(early/mid/late)로 분류합니다.

    Args:
        progress: 0.0 ~ 1.0 범위의 진행도 값
        thresholds: {"p33": float, "p67": float} 형태의 임계값 딕셔너리

    Returns:
        "early" (progress < p33), "mid" (p33 ≤ progress < p67), "late" (progress ≥ p67)
    """
    p33, p67 = thresholds["p33"], thresholds["p67"]
    if progress < p33:
        return "early"
    elif progress < p67:
        return "mid"
    else:
        return "late"


def _get_win_probs_from_env(eval_env: PuertoRicoEnv) -> List[float]:
    """
    IS-MCTS를 이용해 주어진 환경 상태에서 모든 플레이어의 승률을 추정합니다.

    IS-MCTS 에이전트를 생성하고 get_action_and_value()를 실행해
    _last_win_probs에 저장된 전체 플레이어 승률을 반환합니다.

    Args:
        eval_env: IS-MCTS로 평가할 환경 (복사본; 내부적으로 수정됩니다)

    Returns:
        [V̂(s, 0), V̂(s, 1), V̂(s, 2)]: 각 플레이어의 승률 추정값
    """
    ismcts = ISMCTSAgent(
        num_simulations=ISMCTS_SIMULATIONS,
        num_determinizations=ISMCTS_DETERMINIZATIONS,
    )
    ismcts.set_env(eval_env)

    agent_name = eval_env.agent_selection
    obs = eval_env.observe(agent_name)
    mask = obs["action_mask"]
    mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
    obs_t = torch.zeros(1)

    ismcts.get_action_and_value(obs_t, mask_t)
    return [
        float(ismcts._last_win_probs.get(i, 1.0 / NUM_PLAYERS))
        for i in range(NUM_PLAYERS)
    ]


def _get_terminal_win_probs(env: PuertoRicoEnv) -> List[float]:
    """
    게임 종료 후 최종 보상으로부터 각 플레이어의 승률을 계산합니다.

    보상이 +1.0인 플레이어가 승자이며, 동점 시 승리 확률을 균등 분배합니다.
    (합계 = 1.0 보장)

    Args:
        env: 게임이 종료된 환경 인스턴스

    Returns:
        [v̂(s', 0), v̂(s', 1), v̂(s', 2)]: 승자=1/승자수, 패자=0.0
    """
    rewards = [env.rewards.get(f"player_{i}", 0.0) for i in range(NUM_PLAYERS)]
    winners = [i for i in range(NUM_PLAYERS) if rewards[i] > 0]
    if not winners:
        return [1.0 / NUM_PLAYERS] * NUM_PLAYERS
    win_val = 1.0 / len(winners)
    return [win_val if i in winners else 0.0 for i in range(NUM_PLAYERS)]


def _step_agent_once(env: PuertoRicoEnv, agents: List[ActionValueAgent]) -> None:
    """
    현재 에이전트의 행동을 ActionValueAgent로 계산해 환경에 적용합니다.

    종료된 에이전트의 경우 None을 스텝합니다 (PettingZoo AEC 관례).

    Args:
        env: 스텝을 진행할 환경
        agents: 각 플레이어 인덱스에 대응하는 에이전트 리스트
    """
    agent_name = env.agent_selection
    if env.terminations.get(agent_name, False) or env.truncations.get(agent_name, False):
        env.step(None)
        return

    player_idx = env.agent_name_mapping[agent_name]
    obs = env.observe(agent_name)
    mask = obs["action_mask"]
    mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
    obs_t = torch.zeros(1)

    action_t, _, _, _ = agents[player_idx].get_action_and_value(obs_t, mask_t)
    action = int(action_t.item()) if hasattr(action_t, "item") else int(action_t)
    env.step(action)


# ─────────────────────────────────────────────────────────────────────────────
# 페이즈 임계값 계산
# ─────────────────────────────────────────────────────────────────────────────


def compute_phase_thresholds(num_games: int = 200) -> Dict[str, float]:
    """
    예비 실행(num_games 게임)을 통해 게임 페이즈 임계값(p33, p67)을 계산합니다.

    각 역할 선택 이벤트의 진행도 값을 수집하고 33번째, 67번째 백분위수를 반환합니다.
    임계값은 results/rsaa/phase_thresholds.json에 저장됩니다.

    Args:
        num_games: 예비 실행에 사용할 게임 수 (기본값: 200)

    Returns:
        {"p33": float, "p67": float}: 페이즈 경계 임계값
    """
    thresholds_path = RESULTS_DIR / "phase_thresholds.json"
    if thresholds_path.exists():
        with open(thresholds_path) as f:
            thresholds = json.load(f)
        logger.info(
            f"기존 페이즈 임계값 로드: p33={thresholds['p33']:.4f}, p67={thresholds['p67']:.4f}"
        )
        return thresholds

    logger.info(f"페이즈 임계값 계산 시작 ({num_games}게임 예비 실행)...")
    progress_values: List[float] = []

    # 메인 게임 seed와 충돌하지 않도록 오프셋 적용
    SEED_OFFSET = 1_000_000

    for game_id in tqdm(range(num_games), desc="예비 실행(임계값 계산)"):
        env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
        env.reset(seed=game_id + SEED_OFFSET)

        agents = [ActionValueAgent() for _ in range(NUM_PLAYERS)]
        for agent in agents:
            agent.set_env(env)

        while not all(env.terminations.values()):
            agent_name = env.agent_selection
            if (
                env.terminations.get(agent_name, False)
                or env.truncations.get(agent_name, False)
            ):
                env.step(None)
                continue

            player_idx = env.agent_name_mapping[agent_name]
            phase = env.game.current_phase
            obs = env.observe(agent_name)
            mask = obs["action_mask"]
            mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            obs_t = torch.zeros(1)

            action_t, _, _, _ = agents[player_idx].get_action_and_value(obs_t, mask_t)
            action = int(action_t.item()) if hasattr(action_t, "item") else int(action_t)

            # 역할 선택 이벤트에서만 진행도 수집
            if (
                phase == Phase.END_ROUND
                and action in VALID_ROLE_ACTIONS
                and mask[action] == 1
            ):
                progress_values.append(compute_progress(env))

            env.step(action)

    if not progress_values:
        logger.warning("진행도 값이 수집되지 않았습니다. 기본 임계값(0.33, 0.67)을 사용합니다.")
        thresholds = {"p33": 0.33, "p67": 0.67}
    else:
        arr = np.array(progress_values)
        thresholds = {
            "p33": float(np.percentile(arr, 33)),
            "p67": float(np.percentile(arr, 67)),
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(thresholds_path, "w") as f:
        json.dump(thresholds, f, indent=2)

    logger.info(
        f"페이즈 임계값 저장 완료: p33={thresholds['p33']:.4f}, p67={thresholds['p67']:.4f}"
        f" (총 {len(progress_values)}개 이벤트 기반)"
    )
    return thresholds


# ─────────────────────────────────────────────────────────────────────────────
# 단일 게임 실행 및 이벤트 수집
# ─────────────────────────────────────────────────────────────────────────────


def run_single_game(
    game_id: int,
    phase_thresholds: Dict[str, float],
) -> List[Dict]:
    """
    단일 게임을 실행하며 RSAA 데이터 이벤트를 수집합니다.

    역할 선택 이벤트(Phase.END_ROUND, action ∈ [0,5])마다:
      1. 상태 s 생성: game.select_role() 직후, 실행 전
      2. IS-MCTS로 V̂(s, j) 추정 (모든 플레이어 j)
      3. 역할 실행 완료(Phase.END_ROUND 복귀 또는 게임 종료)까지 진행
      4. IS-MCTS로 V̂(s', j) 추정
      5. gain_sel, gain_pas, RSAA 계산 및 기록

    Args:
        game_id: 게임 고유 ID (재현성을 위해 seed로도 사용)
        phase_thresholds: {"p33": float, "p67": float} 페이즈 경계 임계값

    Returns:
        수집된 이벤트 딕셔너리 리스트
    """
    env = PuertoRicoEnv(num_players=NUM_PLAYERS, random_seed_mode=True)
    env.reset(seed=game_id)

    agents = [ActionValueAgent() for _ in range(NUM_PLAYERS)]
    for agent in agents:
        agent.set_env(env)

    events: List[Dict] = []
    event_id = 0

    while not all(env.terminations.values()):
        agent_name = env.agent_selection
        if (
            env.terminations.get(agent_name, False)
            or env.truncations.get(agent_name, False)
        ):
            env.step(None)
            continue

        player_idx = env.agent_name_mapping[agent_name]
        phase = env.game.current_phase
        obs = env.observe(agent_name)
        mask = obs["action_mask"]
        mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        obs_t = torch.zeros(1)

        action_t, _, _, _ = agents[player_idx].get_action_and_value(obs_t, mask_t)
        action = int(action_t.item()) if hasattr(action_t, "item") else int(action_t)

        # ─── 역할 선택 이벤트 감지 ───────────────────────────────────────
        if (
            phase == Phase.END_ROUND
            and action in VALID_ROLE_ACTIONS
            and mask[action] == 1
        ):
            progress = compute_progress(env)
            phase_label = classify_phase(progress, phase_thresholds)
            selector_idx = player_idx
            role_name = ROLE_NAMES[action]

            # ─── 상태 s 생성 ──────────────────────────────────────────────
            # 역할 카드 공개 후, 실행 시작 전 상태
            # game.select_role()을 직접 호출해 env.step()의 auto-action 실행 전 상태 캡처
            env_s = copy.deepcopy(env)
            env_s.game.select_role(player_idx, Role(action))
            env_s.agent_selection = f"player_{env_s.game.current_player_idx}"

            # ─── V̂(s, j) 추정 ────────────────────────────────────────────
            # game end 여부 확인 (Craftsman 마지막 역할 등 특수 케이스)
            if env_s.game.check_game_end():
                # s 자체가 게임 종료 상태 → _finalize_episode가 안 불렸으므로 균등 처리
                v_before = [1.0 / NUM_PLAYERS] * NUM_PLAYERS
            else:
                eval_env_s = copy.deepcopy(env_s)
                v_before = _get_win_probs_from_env(eval_env_s)

            # ─── 메인 환경에서 역할 선택 실행 ────────────────────────────
            env.step(action)

            # ─── 역할 실행 완료까지 진행 ──────────────────────────────────
            # Phase.END_ROUND 복귀 또는 게임 종료 대기
            while not all(env.terminations.values()):
                if env.game.current_phase == Phase.END_ROUND:
                    break
                _step_agent_once(env, agents)

            # ─── V̂(s', j) 추정 ───────────────────────────────────────────
            if all(env.terminations.values()):
                # 게임 종료 → 최종 보상 기반 승률
                v_after = _get_terminal_win_probs(env)
            else:
                eval_env_sp = copy.deepcopy(env)
                v_after = _get_win_probs_from_env(eval_env_sp)

            # ─── 검증: 승률 합계 ≈ 1.0 ───────────────────────────────────
            sum_before = sum(v_before)
            sum_after = sum(v_after)
            if (
                abs(sum_before - 1.0) > VALIDATION_TOLERANCE
                or abs(sum_after - 1.0) > VALIDATION_TOLERANCE
            ):
                logger.warning(
                    f"[game={game_id}, event={event_id}] 승률 합계 검증 실패 "
                    f"(v_before 합={sum_before:.4f}, v_after 합={sum_after:.4f}). "
                    "이벤트 스킵."
                )
                event_id += 1
                continue

            # ─── Gain 및 RSAA 계산 ────────────────────────────────────────
            gain_sel = float(v_after[selector_idx] - v_before[selector_idx])
            passive_gains = [
                v_after[j] - v_before[j]
                for j in range(NUM_PLAYERS)
                if j != selector_idx
            ]
            gain_pas = float(np.mean(passive_gains))
            rsaa = float(gain_sel - gain_pas)

            events.append(
                {
                    "game_id": game_id,
                    "event_id": event_id,
                    "role": role_name,
                    "phase": phase_label,
                    "progress": float(progress),
                    "selector_idx": selector_idx,
                    "v_before": [float(v) for v in v_before],
                    "v_after": [float(v) for v in v_after],
                    "gain_sel": gain_sel,
                    "gain_pas": gain_pas,
                    "rsaa": rsaa,
                }
            )
            event_id += 1

        else:
            # 일반 행동: 그냥 실행
            env.step(action)

    return events


# ─────────────────────────────────────────────────────────────────────────────
# 멀티프로세싱 워커
# ─────────────────────────────────────────────────────────────────────────────


def _worker_fn(args: Tuple[int, Dict]) -> Tuple[int, List[Dict]]:
    """
    멀티프로세싱 워커 함수. 단일 게임 실행 및 이벤트 수집을 담당합니다.

    각 워커는 독립적인 ISMCTSAgent 인스턴스를 생성하며 공유 상태가 없습니다.
    imap_unordered 환경에서 게임 ID를 결과와 함께 반환해 순서 불일치를 방지합니다.

    Args:
        args: (game_id, phase_thresholds) 튜플

    Returns:
        (game_id, events) 튜플
    """
    game_id, phase_thresholds = args
    try:
        events = run_single_game(game_id, phase_thresholds)
        return game_id, events
    except Exception as exc:
        logger.error(f"게임 {game_id} 처리 중 오류: {exc}", exc_info=True)
        return game_id, []


# ─────────────────────────────────────────────────────────────────────────────
# 요약 통계 계산
# ─────────────────────────────────────────────────────────────────────────────


def compute_summary(events: List[Dict]) -> Dict:
    """
    수집된 이벤트로부터 RSAA 요약 통계를 계산합니다.

    역할 × 페이즈 조합별로 Gain_sel, Gain_pas, RSAA의 평균과 표준편차를 계산합니다.

    Args:
        events: run_single_game()이 반환한 이벤트 딕셔너리 리스트 (전체 게임)

    Returns:
        역할×페이즈 조합별 요약 통계 딕셔너리
    """
    from collections import defaultdict

    bucket: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {"gain_sel": [], "gain_pas": [], "rsaa": []}
    )

    for ev in events:
        key = f"{ev['role']}_{ev['phase']}"
        bucket[key]["gain_sel"].append(ev["gain_sel"])
        bucket[key]["gain_pas"].append(ev["gain_pas"])
        bucket[key]["rsaa"].append(ev["rsaa"])

    summary: Dict = {
        "total_events": len(events),
        "by_role_phase": {},
    }

    for key, vals in sorted(bucket.items()):
        role, phase = key.rsplit("_", 1)
        entry: Dict = {}
        for metric in ("gain_sel", "gain_pas", "rsaa"):
            arr = np.array(vals[metric])
            entry[metric] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "n": int(len(arr)),
            }
        if role not in summary["by_role_phase"]:
            summary["by_role_phase"][role] = {}
        summary["by_role_phase"][role][phase] = entry

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 메인 데이터 수집 파이프라인
# ─────────────────────────────────────────────────────────────────────────────


def collect_rsaa_data(
    total_games: int = 1000,
    pool_size: int = 48,
    checkpoint_interval: int = 50,
    phase_prelim_games: int = 200,
) -> None:
    """
    RSAA 데이터 수집 메인 파이프라인.

    1) 페이즈 임계값 계산 (200 게임 예비 실행 또는 캐시 로드)
    2) 체크포인트 확인 후 미완료 게임만 실행
    3) 멀티프로세싱(48 워커)으로 병렬 실행
    4) 결과를 results/rsaa/raw_events.jsonl에 저장
    5) 50 게임마다 체크포인트 저장
    6) 최종 요약 통계를 results/rsaa/summary.json에 저장

    Args:
        total_games:        수집할 총 게임 수 (기본값: 1000)
        pool_size:          멀티프로세싱 풀 크기 (기본값: 48)
        checkpoint_interval: 체크포인트 저장 간격 (기본값: 50 게임)
        phase_prelim_games: 페이즈 임계값 계산용 예비 게임 수 (기본값: 200)
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = RESULTS_DIR / "checkpoint.json"
    raw_events_path = RESULTS_DIR / "raw_events.jsonl"
    summary_path = RESULTS_DIR / "summary.json"

    # ─── 체크포인트 로드 ──────────────────────────────────────────────────
    completed_game_ids: set = set()
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            ckpt = json.load(f)
        completed_game_ids = set(ckpt.get("completed_game_ids", []))
        logger.info(
            f"체크포인트 발견: {len(completed_game_ids)}게임 완료됨. 나머지부터 재개합니다."
        )
    else:
        # 새 실행: 기존 JSONL 초기화
        raw_events_path.write_text("")

    # ─── 페이즈 임계값 계산 ───────────────────────────────────────────────
    phase_thresholds = compute_phase_thresholds(num_games=phase_prelim_games)

    # ─── 실행할 게임 목록 ─────────────────────────────────────────────────
    remaining_games = [
        gid for gid in range(total_games) if gid not in completed_game_ids
    ]
    if not remaining_games:
        logger.info("모든 게임이 이미 완료되었습니다.")
        return

    logger.info(
        f"총 {total_games}게임 중 {len(remaining_games)}게임 남음. "
        f"{pool_size} 워커로 병렬 실행 시작."
    )

    worker_args = [(gid, phase_thresholds) for gid in remaining_games]

    # ─── 멀티프로세싱 실행 ────────────────────────────────────────────────
    all_events: List[Dict] = []
    newly_completed: List[int] = []

    with multiprocessing.Pool(processes=pool_size) as pool:
        with tqdm(total=len(remaining_games), desc="RSAA 데이터 수집") as pbar:
            for actual_game_id, events in pool.imap_unordered(
                _worker_fn, worker_args, chunksize=1
            ):
                all_events.extend(events)
                newly_completed.append(actual_game_id)
                completed_game_ids.add(actual_game_id)

                # ─── 이벤트 즉시 JSONL에 기록 ─────────────────────────
                with open(raw_events_path, "a") as f:
                    for ev in events:
                        f.write(json.dumps(ev) + "\n")

                pbar.update(1)
                pbar.set_postfix({"이벤트": len(all_events)})

                # ─── 체크포인트 저장 ───────────────────────────────────
                if len(newly_completed) % checkpoint_interval == 0:
                    _save_checkpoint(
                        checkpoint_path, completed_game_ids, len(all_events)
                    )
                    logger.info(
                        f"체크포인트 저장: {len(completed_game_ids)}게임 완료, "
                        f"{len(all_events)}이벤트 수집"
                    )

    # ─── 최종 체크포인트 및 요약 통계 저장 ───────────────────────────────
    _save_checkpoint(checkpoint_path, completed_game_ids, len(all_events))

    # 전체 JSONL 재읽기 (이전 실행 이벤트 포함)
    all_events_full: List[Dict] = []
    if raw_events_path.exists():
        with open(raw_events_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    all_events_full.append(json.loads(line))

    summary = compute_summary(all_events_full)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        f"수집 완료: 총 {len(all_events_full)}개 이벤트 저장 "
        f"({raw_events_path})"
    )
    logger.info(f"요약 통계 저장: {summary_path}")


def _save_checkpoint(
    path: Path, completed_ids: set, num_events: int
) -> None:
    """
    현재 진행 상태를 체크포인트 JSON 파일에 저장합니다.

    Args:
        path:          체크포인트 파일 경로
        completed_ids: 완료된 게임 ID 집합
        num_events:    현재까지 수집된 총 이벤트 수
    """
    ckpt = {
        "completed_game_ids": sorted(completed_ids),
        "num_completed_games": len(completed_ids),
        "num_events": num_events,
    }
    with open(path, "w") as f:
        json.dump(ckpt, f, indent=2)
