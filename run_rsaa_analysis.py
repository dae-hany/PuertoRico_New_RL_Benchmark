#!/usr/bin/env python3
"""
RSAA 데이터 분석 실행 스크립트.

사용법:
    python run_rsaa_analysis.py
    python run_rsaa_analysis.py --bootstrap 5000

입력:
    results/rsaa/raw_events.jsonl       - 수집된 이벤트 (JSON Lines)
    results/rsaa/phase_thresholds.json  - 페이즈 임계값

출력:
    results/rsaa/table_rsaa.csv             - 역할×페이즈 요약 (CSV)
    results/rsaa/table_rsaa.tex             - 논문용 LaTeX tabular
    results/rsaa/fig_rsaa_heatmap.pdf/png   - Gain_sel / Gain_pas 히트맵
    results/rsaa/fig_rsaa_distribution.pdf/png — RSAA 바이올린 플롯
    results/rsaa/fig_phase_distribution.pdf - 게임 페이즈 분포 히스토그램
    results/rsaa/claim_verification.json    - Gain_pas > 0 검증 결과
"""

import argparse
import logging
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).parent.resolve()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.rsaa.analyzer import run_analysis

# ─────────────────────────────────────────────────────────────────────────────
# 로깅 설정
# ─────────────────────────────────────────────────────────────────────────────

Path("results/rsaa").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/rsaa/analysis.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """커맨드라인 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(
        description="RSAA 데이터 분석 파이프라인 (IEEE 논문용 그림/테이블 생성)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10_000,
        help="95%% CI 부트스트랩 반복 횟수",
    )
    return parser.parse_args()


def main() -> None:
    """RSAA 분석을 실행합니다."""
    args = parse_args()

    print("=" * 65)
    print("  RSAA 분석 파이프라인")
    print("=" * 65)
    print(f"  부트스트랩 반복 횟수 : {args.bootstrap:,}")
    print(f"  입력 경로            : results/rsaa/raw_events.jsonl")
    print(f"  출력 경로            : results/rsaa/")
    print("=" * 65 + "\n")

    logger.info(f"분석 시작: bootstrap={args.bootstrap:,}")

    t_start = time.time()
    run_analysis(n_bootstrap=args.bootstrap)
    elapsed = time.time() - t_start

    logger.info(f"분석 완료. 소요 시간: {elapsed:.1f}초")
    print(f"\n완료. 소요 시간: {elapsed:.1f}초")


if __name__ == "__main__":
    main()
