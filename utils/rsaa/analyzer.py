"""
RSAA (Role Selection Advantage Asymmetry) 분석 파이프라인.

수집된 raw_events.jsonl을 읽어 논문 게재용 테이블 및 그림을 생성합니다.

출력 파일:
    results/rsaa/table_rsaa.csv          — 역할×페이즈 요약 테이블
    results/rsaa/table_rsaa.tex          — LaTeX tabular 테이블
    results/rsaa/fig_rsaa_heatmap.pdf/png — Gain_sel / Gain_pas 히트맵
    results/rsaa/fig_rsaa_distribution.pdf/png — RSAA 바이올린 플롯
    results/rsaa/fig_phase_distribution.pdf — 진행도 분포 히스토그램
    results/rsaa/claim_verification.json  — Gain_pas > 0 검증 결과
"""

import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")  # GUI 없는 서버 환경에서 렌더링

logger = logging.getLogger(__name__)
logging.getLogger("fontTools").setLevel(logging.WARNING)  # PDF 임베딩 상세 로그 억제

# ─────────────────────────────────────────────────────────────────────────────
# 경로 상수
# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path("results/rsaa")

ROLE_ORDER = ["Settler", "Mayor", "Builder", "Craftsman", "Trader", "Captain"]
PHASE_ORDER = ["early", "mid", "late"]
PHASE_LABELS = {"early": "Early", "mid": "Mid", "late": "Late"}

# IEEE Transactions on Games 호환 스타일
IEEE_FONT = "DejaVu Sans"
IEEE_FONTSIZE = 11
IEEE_SINGLE_COL = 3.5   # inches
IEEE_DOUBLE_COL = 7.0   # inches


# ─────────────────────────────────────────────────────────────────────────────
# 데이터 로드
# ─────────────────────────────────────────────────────────────────────────────


def load_events(raw_events_path: Path) -> pd.DataFrame:
    """
    raw_events.jsonl을 읽어 DataFrame으로 반환합니다.

    Args:
        raw_events_path: JSONL 파일 경로

    Returns:
        이벤트 DataFrame (비어 있을 경우 빈 DataFrame 반환)
    """
    records = []
    if raw_events_path.exists():
        with open(raw_events_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    if not records:
        logger.warning(f"이벤트 데이터 없음: {raw_events_path}")
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # 역할/페이즈 컬럼을 카테고리형으로 설정해 정렬 보장
    df["role"] = pd.Categorical(df["role"], categories=ROLE_ORDER, ordered=True)
    df["phase"] = pd.Categorical(df["phase"], categories=PHASE_ORDER, ordered=True)
    logger.info(f"이벤트 로드: {len(df):,}건 (역할 {df['role'].nunique()}종, 페이즈 {df['phase'].nunique()}종)")
    return df


def load_phase_thresholds(thresholds_path: Path) -> Dict[str, float]:
    """
    페이즈 임계값 JSON을 로드합니다.

    Args:
        thresholds_path: phase_thresholds.json 경로

    Returns:
        {"p33": float, "p67": float}
    """
    if not thresholds_path.exists():
        logger.warning("phase_thresholds.json 없음. 기본값(0.33, 0.67) 사용.")
        return {"p33": 0.33, "p67": 0.67}
    with open(thresholds_path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# 통계 계산
# ─────────────────────────────────────────────────────────────────────────────


def bootstrap_ci(
    arr: np.ndarray,
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
) -> Tuple[float, float]:
    """
    부트스트랩으로 단측 신뢰 구간을 계산합니다.

    Args:
        arr:          원본 데이터 배열
        n_bootstrap:  부트스트랩 반복 횟수 (기본값: 10,000)
        ci:           신뢰 수준 (기본값: 0.95)

    Returns:
        (lower, upper): 신뢰 구간 하한/상한
    """
    if len(arr) < 2:
        m = float(np.mean(arr)) if len(arr) == 1 else 0.0
        return m, m

    rng = np.random.default_rng(42)
    boot_means = np.array([
        np.mean(rng.choice(arr, size=len(arr), replace=True))
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - ci) / 2
    return float(np.percentile(boot_means, alpha * 100)), float(np.percentile(boot_means, (1 - alpha) * 100))


def significance_stars(p_value: float) -> str:
    """
    p-value를 유의성 별표 문자열로 변환합니다.

    Args:
        p_value: t-test에서 계산된 p-value

    Returns:
        "***" (p<0.001), "**" (p<0.01), "*" (p<0.05), "" (비유의)
    """
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return ""


def compute_cell_stats(
    arr: np.ndarray,
    n_bootstrap: int = 10_000,
) -> Dict:
    """
    단일 셀(역할×페이즈)의 통계 지표를 계산합니다.

    H0: mean = 0에 대한 단측 t-test도 포함합니다.

    Args:
        arr:         해당 셀의 데이터 배열
        n_bootstrap: 부트스트랩 반복 횟수

    Returns:
        {mean, ci_lo, ci_hi, n, t_stat, p_value, stars} 딕셔너리
    """
    n = len(arr)
    mean = float(np.mean(arr)) if n > 0 else 0.0
    ci_lo, ci_hi = bootstrap_ci(arr, n_bootstrap=n_bootstrap)

    if n >= 2:
        t_stat, p_value = stats.ttest_1samp(arr, popmean=0.0)
        t_stat, p_value = float(t_stat), float(p_value)
    else:
        t_stat, p_value = 0.0, 1.0

    return {
        "mean": mean,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "n": n,
        "t_stat": t_stat,
        "p_value": p_value,
        "stars": significance_stars(p_value),
    }


def build_stats_table(
    df: pd.DataFrame,
    n_bootstrap: int = 10_000,
) -> pd.DataFrame:
    """
    역할 × 페이즈별로 Gain_sel, Gain_pas, RSAA 통계를 계산합니다.

    Args:
        df:          이벤트 DataFrame
        n_bootstrap: 부트스트랩 반복 횟수

    Returns:
        MultiIndex 컬럼을 가진 요약 DataFrame
    """
    rows = []
    for role in ROLE_ORDER:
        for phase in PHASE_ORDER:
            mask = (df["role"] == role) & (df["phase"] == phase)
            sub = df[mask]
            row = {"role": role, "phase": phase}

            for metric in ("gain_sel", "gain_pas", "rsaa"):
                arr = sub[metric].values if len(sub) > 0 else np.array([])
                cell = compute_cell_stats(arr, n_bootstrap=n_bootstrap)
                for k, v in cell.items():
                    row[f"{metric}__{k}"] = v

            rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Analysis 1: 논문용 테이블
# ─────────────────────────────────────────────────────────────────────────────


def save_table_rsaa(stats_df: pd.DataFrame) -> None:
    """
    RSAA 요약 테이블을 CSV 및 LaTeX 형식으로 저장합니다.

    각 셀에 "mean ± 95%CI" 형식과 유의성 별표를 포함합니다.

    Args:
        stats_df: build_stats_table()이 반환한 요약 DataFrame
    """
    # ─── CSV 저장 ────────────────────────────────────────────────────────────
    csv_rows = []
    for _, row in stats_df.iterrows():
        csv_row = {
            "Role": row["role"],
            "Phase": row["phase"],
        }
        for metric, label in [("gain_sel", "Gain_sel"), ("gain_pas", "Gain_pas"), ("rsaa", "RSAA")]:
            mean = row[f"{metric}__mean"]
            ci_lo = row[f"{metric}__ci_lo"]
            ci_hi = row[f"{metric}__ci_hi"]
            n = int(row[f"{metric}__n"])
            stars = row[f"{metric}__stars"]
            half_ci = (ci_hi - ci_lo) / 2
            csv_row[f"{label}_mean"] = f"{mean:+.4f}"
            csv_row[f"{label}_95CI"] = f"±{half_ci:.4f}"
            if metric in ("gain_pas",):
                csv_row[f"{label}_pvalue"] = f"{row[f'{metric}__p_value']:.4f}"
                csv_row[f"{label}_sig"] = stars
            csv_row[f"{label}_N"] = n
        csv_rows.append(csv_row)

    csv_df = pd.DataFrame(csv_rows)
    csv_path = RESULTS_DIR / "table_rsaa.csv"
    csv_df.to_csv(csv_path, index=False)
    logger.info(f"CSV 테이블 저장: {csv_path}")

    # ─── LaTeX 저장 ──────────────────────────────────────────────────────────
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{RSAA Statistics by Role and Game Phase. "
        r"Mean $\pm$ bootstrapped 95\% CI ($n=10{,}000$). "
        r"Significance of $H_0\text{: Gain}_\text{pas}=0$ "
        r"by one-sample $t$-test: $*p{<}0.05$, $**p{<}0.01$, $***p{<}0.001$.}",
        r"\label{tab:rsaa}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{ll rrr r}",
        r"\toprule",
        r"Role & Phase & Gain$_\text{sel}$ & Gain$_\text{pas}$ & RSAA & $N$ \\",
        r"\midrule",
    ]

    prev_role = None
    for _, row in stats_df.iterrows():
        role = row["role"]
        phase = row["phase"]
        role_str = role if role != prev_role else ""
        prev_role = role

        def fmt_cell(metric: str) -> str:
            mean = row[f"{metric}__mean"]
            ci_lo = row[f"{metric}__ci_lo"]
            ci_hi = row[f"{metric}__ci_hi"]
            half_ci = (ci_hi - ci_lo) / 2
            stars = row[f"{metric}__stars"]
            star_str = f"$^{{{stars}}}$" if stars else ""
            return f"${mean:+.3f}_{{\\pm{half_ci:.3f}}}${star_str}"

        n = int(row["gain_sel__n"])
        tex_lines.append(
            f"{role_str} & {PHASE_LABELS[phase]} & "
            f"{fmt_cell('gain_sel')} & "
            f"{fmt_cell('gain_pas')} & "
            f"{fmt_cell('rsaa')} & "
            f"{n} \\\\"
        )

        if phase == "late" and role != ROLE_ORDER[-1]:
            tex_lines.append(r"\midrule")

    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    tex_path = RESULTS_DIR / "table_rsaa.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")
    logger.info(f"LaTeX 테이블 저장: {tex_path}")


# ─────────────────────────────────────────────────────────────────────────────
# IEEE 스타일 설정 헬퍼
# ─────────────────────────────────────────────────────────────────────────────


def _apply_ieee_style(ax: plt.Axes) -> None:
    """
    matplotlib Axes에 IEEE Transactions 호환 스타일을 적용합니다.

    Args:
        ax: 스타일을 적용할 matplotlib Axes 객체
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=IEEE_FONTSIZE - 1)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname(IEEE_FONT)


def _ieee_rcparams() -> Dict:
    """IEEE 호환 matplotlib rcParams 딕셔너리를 반환합니다."""
    return {
        "font.family": IEEE_FONT,
        "font.size": IEEE_FONTSIZE,
        "axes.titlesize": IEEE_FONTSIZE,
        "axes.labelsize": IEEE_FONTSIZE,
        "xtick.labelsize": IEEE_FONTSIZE - 1,
        "ytick.labelsize": IEEE_FONTSIZE - 1,
        "legend.fontsize": IEEE_FONTSIZE - 1,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,   # TrueType 임베딩 (IEEE 제출 요건)
        "ps.fonttype": 42,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Analysis 2: RSAA 히트맵
# ─────────────────────────────────────────────────────────────────────────────


def save_heatmap(stats_df: pd.DataFrame) -> None:
    """
    Gain_sel과 Gain_pas를 나란히 표시한 히트맵을 저장합니다.

    왼쪽: Gain_sel (Blues), 오른쪽: Gain_pas (Oranges, 유의성 별표 포함).
    행 = 역할 6종, 열 = 페이즈 3종 (Early / Mid / Late).

    Args:
        stats_df: build_stats_table()이 반환한 요약 DataFrame
    """
    with plt.rc_context(_ieee_rcparams()):
        fig, axes = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL, 3.8))

        for ax_idx, (metric, cmap, title) in enumerate([
            ("gain_sel", "Blues",   "Gain$_{\\mathrm{sel}}$"),
            ("gain_pas", "Oranges", "Gain$_{\\mathrm{pas}}$"),
        ]):
            ax = axes[ax_idx]

            # 히트맵용 2D 행렬 구성 (행=역할, 열=페이즈)
            mat_mean = np.zeros((len(ROLE_ORDER), len(PHASE_ORDER)))
            mat_ci   = np.zeros((len(ROLE_ORDER), len(PHASE_ORDER)))
            mat_stars = [[""] * len(PHASE_ORDER) for _ in ROLE_ORDER]

            for ri, role in enumerate(ROLE_ORDER):
                for pi, phase in enumerate(PHASE_ORDER):
                    mask = (stats_df["role"] == role) & (stats_df["phase"] == phase)
                    row = stats_df[mask]
                    if row.empty:
                        continue
                    row = row.iloc[0]
                    mat_mean[ri, pi] = row[f"{metric}__mean"]
                    half_ci = (row[f"{metric}__ci_hi"] - row[f"{metric}__ci_lo"]) / 2
                    mat_ci[ri, pi] = half_ci
                    if metric == "gain_pas":
                        mat_stars[ri][pi] = row[f"{metric}__stars"]

            # 색상 범위 대칭 설정
            vmax = max(abs(mat_mean).max(), 0.001)
            im = ax.imshow(mat_mean, cmap=cmap, aspect="auto",
                           vmin=-vmax, vmax=vmax)

            # 셀 주석
            for ri in range(len(ROLE_ORDER)):
                for pi in range(len(PHASE_ORDER)):
                    mean_v = mat_mean[ri, pi]
                    ci_v   = mat_ci[ri, pi]
                    stars  = mat_stars[ri][pi]
                    cell_text = f"{mean_v:+.3f}\n(±{ci_v:.3f}){stars}"
                    # 배경 밝기에 따라 텍스트 색 결정
                    brightness = abs(mean_v) / (vmax + 1e-9)
                    txt_color = "white" if brightness > 0.5 else "black"
                    ax.text(pi, ri, cell_text, ha="center", va="center",
                            fontsize=8, color=txt_color,
                            fontfamily=IEEE_FONT)

            ax.set_xticks(range(len(PHASE_ORDER)))
            ax.set_xticklabels([PHASE_LABELS[p] for p in PHASE_ORDER])
            ax.set_yticks(range(len(ROLE_ORDER)))
            ax.set_yticklabels(ROLE_ORDER)
            ax.set_xlabel("Game Phase", fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE)
            if ax_idx == 0:
                ax.set_ylabel("Role", fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE)

            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(title, fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE - 1)
            cbar.ax.tick_params(labelsize=IEEE_FONTSIZE - 2)

            ax.set_title(title, fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE, pad=6)

        fig.tight_layout(rect=[0, 0, 1, 0.97])

        for ext in ("pdf", "png"):
            path = RESULTS_DIR / f"fig_rsaa_heatmap.{ext}"
            fig.savefig(path)
            logger.info(f"히트맵 저장: {path}")
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Analysis 3: RSAA 분포 바이올린 플롯
# ─────────────────────────────────────────────────────────────────────────────


def save_distribution_plot(df: pd.DataFrame) -> None:
    """
    역할별 RSAA 분포를 페이즈별로 구분한 바이올린 플롯을 저장합니다.

    y=0 기준선을 포함해 양/음 RSAA를 시각적으로 구분합니다.

    Args:
        df: 이벤트 DataFrame
    """
    # 색맹 친화적 팔레트 (Wong, 2011)
    CB_PALETTE = {
        "early": "#0072B2",  # blue
        "mid":   "#E69F00",  # orange
        "late":  "#009E73",  # green
    }

    with plt.rc_context(_ieee_rcparams()):
        fig, axes = plt.subplots(2, 3, figsize=(IEEE_DOUBLE_COL, 5.0), sharey=True)
        axes_flat = axes.flatten()

        for ax_idx, role in enumerate(ROLE_ORDER):
            ax = axes_flat[ax_idx]
            role_df = df[df["role"] == role]

            parts_list = []
            positions = []
            for pi, phase in enumerate(PHASE_ORDER):
                phase_data = role_df[role_df["phase"] == phase]["rsaa"].values
                if len(phase_data) < 2:
                    continue
                vp = ax.violinplot(
                    [phase_data],
                    positions=[pi],
                    widths=0.6,
                    showmedians=True,
                    showextrema=False,
                )
                color = CB_PALETTE[phase]
                for pc in vp["bodies"]:
                    pc.set_facecolor(color)
                    pc.set_alpha(0.6)
                vp["cmedians"].set_color("black")
                vp["cmedians"].set_linewidth(1.5)
                parts_list.append((color, PHASE_LABELS[phase]))
                positions.append(pi)

            ax.axhline(y=0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
            ax.set_title(role, fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE)
            ax.set_xticks(range(len(PHASE_ORDER)))
            ax.set_xticklabels([PHASE_LABELS[p] for p in PHASE_ORDER],
                               fontsize=IEEE_FONTSIZE - 2)
            ax.set_xlabel("Phase", fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE - 1)
            if ax_idx % 3 == 0:
                ax.set_ylabel("RSAA", fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE)
            _apply_ieee_style(ax)

        # 범례 (오른쪽 여백 외부)
        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, fc=CB_PALETTE[p], alpha=0.6, label=PHASE_LABELS[p])
            for p in PHASE_ORDER
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.5, -0.02),
            fontsize=IEEE_FONTSIZE - 1,
            frameon=False,
        )

        fig.tight_layout(rect=[0, 0.04, 1, 1])

        for ext in ("pdf", "png"):
            path = RESULTS_DIR / f"fig_rsaa_distribution.{ext}"
            fig.savefig(path)
            logger.info(f"분포 플롯 저장: {path}")
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Analysis 4: Gain_pas > 0 검증
# ─────────────────────────────────────────────────────────────────────────────


def verify_gain_pas_claim(stats_df: pd.DataFrame, df: pd.DataFrame) -> Dict:
    """
    역할×페이즈별로 Gain_pas > 0 주장을 검증합니다.

    두 조건을 모두 충족해야 CLAIM SUPPORTED:
      1) fraction(gain_pas > 0) > 0.5
      2) one-sample t-test p-value < 0.05 (H0: gain_pas = 0)

    Args:
        stats_df: build_stats_table()이 반환한 요약 DataFrame
        df:       이벤트 DataFrame

    Returns:
        {role: {phase: {fraction, p_value, status}}} 형태의 검증 결과
    """
    result: Dict = {}

    for role in ROLE_ORDER:
        result[role] = {}
        for phase in PHASE_ORDER:
            mask = (df["role"] == role) & (df["phase"] == phase)
            sub = df[mask]["gain_pas"].values
            n = len(sub)

            if n == 0:
                result[role][phase] = {
                    "n": 0, "fraction_positive": None,
                    "p_value": None, "status": "NO_DATA",
                }
                continue

            fraction = float(np.mean(sub > 0))

            stat_mask = (stats_df["role"] == role) & (stats_df["phase"] == phase)
            p_value = float(stats_df[stat_mask]["gain_pas__p_value"].iloc[0])

            supported = (fraction > 0.5) and (p_value < 0.05)
            status = "SUPPORTED" if supported else "INCONCLUSIVE"

            result[role][phase] = {
                "n": n,
                "fraction_positive": round(fraction, 4),
                "p_value": round(p_value, 6),
                "status": status,
            }

    claim_path = RESULTS_DIR / "claim_verification.json"
    with open(claim_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"주장 검증 결과 저장: {claim_path}")

    return result


def print_claim_summary(claim_result: Dict) -> None:
    """
    Gain_pas > 0 주장 검증 결과를 콘솔에 표로 출력합니다.

    Args:
        claim_result: verify_gain_pas_claim()이 반환한 딕셔너리
    """
    print("\n" + "=" * 65)
    print("  Gain_pas > 0 주장 검증 결과")
    print("=" * 65)
    header = f"{'Role':<12} {'Phase':<8} {'Frac>0':>7} {'p-value':>10} {'Status'}"
    print(header)
    print("-" * 65)

    supported_count = 0
    total_count = 0

    for role in ROLE_ORDER:
        for phase in PHASE_ORDER:
            cell = claim_result[role][phase]
            if cell["status"] == "NO_DATA":
                frac_str = "N/A"
                p_str    = "N/A"
                status   = "NO_DATA"
            else:
                frac_str = f"{cell['fraction_positive']:.3f}"
                p_str    = f"{cell['p_value']:.4f}"
                status   = cell["status"]

            icon = "✓" if status == "SUPPORTED" else ("⚠" if status == "INCONCLUSIVE" else "-")
            print(f"{role:<12} {PHASE_LABELS[phase]:<8} {frac_str:>7} {p_str:>10} {icon} {status}")

            if status in ("SUPPORTED", "INCONCLUSIVE"):
                total_count += 1
                if status == "SUPPORTED":
                    supported_count += 1

    print("-" * 65)
    if total_count > 0:
        print(f"  총 {total_count}개 셀 중 {supported_count}개 SUPPORTED "
              f"({100*supported_count/total_count:.1f}%)")
    print("=" * 65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Analysis 5: 게임 페이즈 분포
# ─────────────────────────────────────────────────────────────────────────────


def save_phase_distribution(df: pd.DataFrame, thresholds: Dict[str, float]) -> None:
    """
    진행도(progress) 값의 히스토그램을 tertile 경계와 함께 저장합니다.

    Early / Mid / Late 구간이 균등하게 분배됨을 시각적으로 확인합니다.

    Args:
        df:         이벤트 DataFrame
        thresholds: {"p33": float, "p67": float} 페이즈 경계
    """
    with plt.rc_context(_ieee_rcparams()):
        fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 2.8))

        p33 = thresholds["p33"]
        p67 = thresholds["p67"]
        progress = df["progress"].values if len(df) > 0 else np.array([])

        if len(progress) > 0:
            ax.hist(progress, bins=40, color="#4878CF", alpha=0.7, edgecolor="white",
                    linewidth=0.3)

        ax.axvline(p33, color="#E24A33", linewidth=1.2, linestyle="--",
                   label=f"$p_{{33}}$={p33:.2f}")
        ax.axvline(p67, color="#348ABD", linewidth=1.2, linestyle="--",
                   label=f"$p_{{67}}$={p67:.2f}")

        ymax = ax.get_ylim()[1] if len(progress) > 0 else 10
        ax.text((0 + p33) / 2, ymax * 0.92, "Early", ha="center",
                fontsize=IEEE_FONTSIZE - 2, fontfamily=IEEE_FONT, color="#444")
        ax.text((p33 + p67) / 2, ymax * 0.92, "Mid", ha="center",
                fontsize=IEEE_FONTSIZE - 2, fontfamily=IEEE_FONT, color="#444")
        ax.text((p67 + 1.0) / 2, ymax * 0.92, "Late", ha="center",
                fontsize=IEEE_FONTSIZE - 2, fontfamily=IEEE_FONT, color="#444")

        ax.set_xlabel("Game Progress", fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE)
        ax.set_ylabel("Event Count", fontfamily=IEEE_FONT, fontsize=IEEE_FONTSIZE)
        ax.legend(loc="upper left", frameon=False, fontsize=IEEE_FONTSIZE - 2)
        _apply_ieee_style(ax)

        fig.tight_layout()

        path = RESULTS_DIR / "fig_phase_distribution.pdf"
        fig.savefig(path)
        logger.info(f"페이즈 분포 그래프 저장: {path}")
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 최종 콘솔 요약 출력
# ─────────────────────────────────────────────────────────────────────────────


def print_final_summary(df: pd.DataFrame, claim_result: Dict) -> None:
    """
    분석 완료 후 콘솔에 최종 요약을 출력합니다.

    출력 내용:
      1) 역할별 총 이벤트 수
      2) 주장 검증 요약
      3) 생성된 파일 목록

    Args:
        df:           이벤트 DataFrame
        claim_result: verify_gain_pas_claim()이 반환한 딕셔너리
    """
    print("\n" + "=" * 65)
    print("  역할별 총 이벤트 수")
    print("=" * 65)
    if len(df) > 0:
        role_counts = df["role"].value_counts().reindex(ROLE_ORDER, fill_value=0)
        for role, cnt in role_counts.items():
            print(f"  {role:<12}: {cnt:>6,}건")
        print(f"  {'합계':<12}: {len(df):>6,}건")
    else:
        print("  (데이터 없음)")
    print("=" * 65)

    print_claim_summary(claim_result)

    print("=" * 65)
    print("  생성된 파일 목록")
    print("=" * 65)
    generated = [
        "results/rsaa/table_rsaa.csv",
        "results/rsaa/table_rsaa.tex",
        "results/rsaa/fig_rsaa_heatmap.pdf",
        "results/rsaa/fig_rsaa_heatmap.png",
        "results/rsaa/fig_rsaa_distribution.pdf",
        "results/rsaa/fig_rsaa_distribution.png",
        "results/rsaa/fig_phase_distribution.pdf",
        "results/rsaa/claim_verification.json",
    ]
    for f in generated:
        path = Path(f)
        exists = "✓" if path.exists() else "✗ (미생성)"
        print(f"  {exists}  {f}")
    print("=" * 65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# 메인 분석 파이프라인
# ─────────────────────────────────────────────────────────────────────────────


def run_analysis(n_bootstrap: int = 10_000) -> None:
    """
    RSAA 분석 전체 파이프라인을 실행합니다.

    데이터가 없으면 경고를 출력하고 종료합니다.
    데이터가 있으면 5종 분석을 모두 수행하고 결과를 저장합니다.

    Args:
        n_bootstrap: 95% CI 계산용 부트스트랩 반복 횟수 (기본값: 10,000)
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_events_path  = RESULTS_DIR / "raw_events.jsonl"
    thresholds_path  = RESULTS_DIR / "phase_thresholds.json"

    df         = load_events(raw_events_path)
    thresholds = load_phase_thresholds(thresholds_path)

    if df.empty:
        print(
            "\n[경고] 분석할 데이터가 없습니다.\n"
            "  먼저 데이터 수집을 실행하세요:\n"
            "    python run_rsaa_collection.py\n"
        )
        return

    logger.info(f"통계 테이블 계산 중 (bootstrap n={n_bootstrap:,})...")
    stats_df = build_stats_table(df, n_bootstrap=n_bootstrap)

    logger.info("Analysis 1: 논문용 테이블 생성...")
    save_table_rsaa(stats_df)

    logger.info("Analysis 2: RSAA 히트맵 생성...")
    save_heatmap(stats_df)

    logger.info("Analysis 3: RSAA 분포 바이올린 플롯 생성...")
    save_distribution_plot(df)

    logger.info("Analysis 4: Gain_pas > 0 주장 검증...")
    claim_result = verify_gain_pas_claim(stats_df, df)

    logger.info("Analysis 5: 게임 페이즈 분포 그래프 생성...")
    save_phase_distribution(df, thresholds)

    print_final_summary(df, claim_result)
