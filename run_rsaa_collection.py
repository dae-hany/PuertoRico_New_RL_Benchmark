#!/usr/bin/env python3
"""
RSAA 데이터 수집 실행 스크립트.

사용법:
    python run_rsaa_collection.py
    python run_rsaa_collection.py --total-games 500 --pool-size 32

출력:
    results/rsaa/phase_thresholds.json  - 페이즈 임계값 (p33, p67)
    results/rsaa/raw_events.jsonl       - 수집된 이벤트 (JSON Lines)
    results/rsaa/summary.json           - 역할×페이즈별 요약 통계
    results/rsaa/checkpoint.json        - 중단/재개용 체크포인트

IS-MCTS 파라미터:
    num_simulations=100, num_determinizations=5 (data_collector.py 참조)
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가 (스크립트를 어느 위치에서 실행해도 동작)
_ROOT = Path(__file__).parent.resolve()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.rsaa.data_collector import (
    ISMCTS_DETERMINIZATIONS,
    ISMCTS_SIMULATIONS,
    NUM_PLAYERS,
    collect_rsaa_data,
)


# ─────────────────────────────────────────────────────────────────────────────
# 로깅 설정
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/rsaa/run.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 런타임 추정
# ─────────────────────────────────────────────────────────────────────────────

def _estimate_runtime(total_games: int, pool_size: int) -> None:
    """
    예상 총 실행 시간을 계산하고 출력합니다.

    추정 근거 (3인 ActionValueAgent 게임 기준):
      - 게임당 평균 역할 선택 이벤트: ~18회 (라운드당 3회 × ~6라운드)
      - 이벤트당 IS-MCTS 호출: 2회 (상태 s, s')
      - IS-MCTS 1회 = num_simulations × num_determinizations 롤아웃
      - 롤아웃 1회 ≈ ~150 게임 스텝 × ~1ms/스텝 ≈ 0.15s
      - IS-MCTS 1회 ≈ 100 × 5 × 0.15s = 75s  (실제는 deep copy 오버헤드 포함)
      - 이벤트당 ≈ 150s → 게임당 ≈ 2,700s (실제 딥카피 포함 약 3~4배 변동 가능)
      - 48 워커로 단순 분할 시 게임당 순 처리 시간은 더 짧음

    실측 기반 보정:
      - ActionValueAgent 스텝은 실제로 매우 빠름 (~0.1ms)
      - deep copy 비용이 IS-MCTS 시간의 상당 부분 차지
      - 경험적으로 IS-MCTS(100 sim, 5 det) ≈ 30~120초 (하드웨어 의존)

    Args:
        total_games: 수집할 총 게임 수
        pool_size:   병렬 워커 수
    """
    events_per_game = 18          # 평균 역할 선택 이벤트 수
    ismcts_calls_per_event = 2    # s와 s' 각 1회
    sec_per_ismcts_call = 60.0    # IS-MCTS 1회 예상 소요 시간(초)

    sec_per_game = events_per_game * ismcts_calls_per_event * sec_per_ismcts_call
    total_sec_serial = total_games * sec_per_game
    total_sec_parallel = total_sec_serial / pool_size

    hours_parallel = total_sec_parallel / 3600

    print("=" * 65)
    print("  RSAA 데이터 수집 파이프라인")
    print("=" * 65)
    print(f"  총 게임 수         : {total_games:,}")
    print(f"  병렬 워커 수       : {pool_size}")
    print(f"  플레이어 수        : {NUM_PLAYERS}")
    print(f"  IS-MCTS 시뮬레이션 : {ISMCTS_SIMULATIONS} × {ISMCTS_DETERMINIZATIONS} 결정화")
    print()
    print(f"  [추정 런타임]")
    print(f"  게임당 이벤트       : ~{events_per_game}회")
    print(f"  IS-MCTS 호출/이벤트 : {ismcts_calls_per_event}회 (s, s')")
    print(f"  IS-MCTS 1회         : ~{sec_per_ismcts_call:.0f}초 (하드웨어 의존)")
    print(f"  단순 직렬 총 시간   : ~{total_sec_serial / 3600:.1f}시간")
    print(f"  {pool_size}워커 병렬 예상   : ~{hours_parallel:.1f}시간")
    print(f"  (실제 시간은 하드웨어/복사 오버헤드에 따라 2~4배 변동 가능)")
    print("=" * 65)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """커맨드라인 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(
        description="RSAA 데이터 수집 파이프라인 (Puerto Rico IS-MCTS 기반)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--total-games",
        type=int,
        default=1000,
        help="수집할 총 게임 수",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=48,
        help="멀티프로세싱 풀 워커 수 (권장: nproc의 40%% = 51코어 중 48)",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=50,
        help="체크포인트 저장 간격 (게임 수)",
    )
    parser.add_argument(
        "--prelim-games",
        type=int,
        default=200,
        help="페이즈 임계값 계산용 예비 실행 게임 수",
    )
    return parser.parse_args()


def main() -> None:
    """RSAA 데이터 수집을 실행합니다."""
    args = parse_args()

    # results/rsaa 디렉터리 사전 생성 (로그 파일 생성 전 필요)
    Path("results/rsaa").mkdir(parents=True, exist_ok=True)

    _estimate_runtime(args.total_games, args.pool_size)

    logger.info(
        f"수집 시작: total_games={args.total_games}, "
        f"pool_size={args.pool_size}, "
        f"checkpoint_interval={args.checkpoint_interval}, "
        f"prelim_games={args.prelim_games}"
    )

    t_start = time.time()
    collect_rsaa_data(
        total_games=args.total_games,
        pool_size=args.pool_size,
        checkpoint_interval=args.checkpoint_interval,
        phase_prelim_games=args.prelim_games,
    )
    elapsed = time.time() - t_start

    logger.info(
        f"수집 완료. 실제 소요 시간: {elapsed / 3600:.2f}시간 "
        f"({elapsed:.0f}초)"
    )
    print(f"\n완료. 실제 소요 시간: {elapsed / 3600:.2f}시간 ({elapsed:.0f}초)")


if __name__ == "__main__":
    # 멀티프로세싱 안전 실행 (특히 macOS/Windows fork 이슈 방지)
    multiprocessing_start_method = "fork"  # Linux에서는 fork가 기본값
    import multiprocessing
    try:
        multiprocessing.set_start_method(multiprocessing_start_method, force=False)
    except RuntimeError:
        pass  # 이미 설정된 경우 무시

    main()
