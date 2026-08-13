"""
analyze_process.py — E4 process metrics & strategy archetypes (addendum A4).

Reads the per-game JSONL written by evaluate.py (Protocol v2) and contrasts
HOW policies play, not just how often they win. All figures come from the
common-opponent cells (agent 0 = policy under test, seats 1-2 = AVA), so the
comparison is like-for-like.

Archetype clustering follows the preregistered 50/50 discovery/confirmation
split: the cluster model is fit on the discovery half only, and every reported
statistic comes from the held-out confirmation half.
"""

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
BASE = os.path.join(ROOT, "results/rerun_20260804")

FEATURES = ["shipping_vp", "building_vp", "bonus_vp",
            "goods_produced", "doubloons_earned"]


def load_cell(run: str):
    """Per-game stats of the agent under test (agent index 0) in one run."""
    out = []
    for path in sorted(glob.glob(f"{BASE}/{run}/eval_common_ava/games_*.jsonl")):
        for line in open(path):
            g = json.loads(line)
            if g.get("type") != "game":
                continue
            seat = g["seating"].index(0)          # seat occupied by agent 0
            ps = g["episode_metrics"]["player_stats"][f"player_{seat}"]
            rec = {k: ps[k] for k in FEATURES}
            rec["total_vp"] = ps["total_vp"]
            rec["won"] = 1.0 if 0 in g["winners_agent"] else 0.0
            rec["ep_steps"] = g["ep_steps"]
            rec["roles"] = g["episode_metrics"]["role_selections"]
            out.append(rec)
    return out


def family(prefix: str, n_seeds: int = 5):
    games = []
    for s in range(n_seeds):
        games += load_cell(f"{prefix}{s}")
    return games


def describe(name: str, games: list):
    if not games:
        print(f"{name:26s} (no data)")
        return None
    arr = {k: np.array([g[k] for g in games], float) for k in FEATURES + ["total_vp", "ep_steps", "won"]}
    vp = arr["total_vp"]
    print(f"{name:26s} n={len(games):5d} VP={vp.mean():5.1f} "
          f"| ship {arr['shipping_vp'].mean():5.1f} ({100*arr['shipping_vp'].mean()/vp.mean():4.1f}%) "
          f"bld {arr['building_vp'].mean():4.1f} bonus {arr['bonus_vp'].mean():4.1f} "
          f"| goods {arr['goods_produced'].mean():5.1f} doubl {arr['doubloons_earned'].mean():5.1f} "
          f"| len {arr['ep_steps'].mean():5.0f}")
    return arr


def contrast(a: dict, b: dict, la: str, lb: str):
    print(f"\n{la} vs {lb} — 게임 단위 Welch t (프로세스 지표):")
    for k in FEATURES + ["total_vp", "ep_steps"]:
        t = stats.ttest_ind(a[k], b[k], equal_var=False)
        d = (a[k].mean() - b[k].mean()) / np.sqrt((a[k].var() + b[k].var()) / 2)
        flag = "***" if t.pvalue < 1e-3 else ("*" if t.pvalue < .05 else "")
        print(f"  {k:18s} {a[k].mean():7.2f} vs {b[k].mean():7.2f}  "
              f"Δ={a[k].mean()-b[k].mean():+7.2f}  d={d:+5.2f}  p={t.pvalue:.2g} {flag}")


def archetypes(games: list, label: str, k: int = 3, seed: int = 0):
    """50/50 discovery/confirmation split (preregistered)."""
    X = np.array([[g[f] for f in FEATURES] for g in games], float)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    half = len(X) // 2
    disc, conf = perm[:half], perm[half:]
    mu, sd = X[disc].mean(0), X[disc].std(0) + 1e-9
    Z = (X - mu) / sd
    # k-means on the discovery half only
    C = Z[disc][rng.choice(half, k, replace=False)]
    for _ in range(60):
        lab = np.argmin(((Z[disc][:, None, :] - C[None]) ** 2).sum(-1), 1)
        for j in range(k):
            if (lab == j).any():
                C[j] = Z[disc][lab == j].mean(0)
    lab_conf = np.argmin(((Z[conf][:, None, :] - C[None]) ** 2).sum(-1), 1)
    won = np.array([g["won"] for g in games])[conf]
    vp = np.array([g["total_vp"] for g in games])[conf]
    print(f"\n{label} — 아키타입 (확인 세트 n={len(conf)}, 모델은 발견 세트에서만 적합):")
    for j in range(k):
        m = lab_conf == j
        if not m.any():
            continue
        centre = C[j] * sd + mu
        print(f"  C{j}: {m.sum():5d}게임 ({100*m.mean():4.1f}%) 승률 {won[m].mean():.3f} "
              f"VP {vp[m].mean():5.1f} | " +
              " ".join(f"{f[:5]}={centre[i]:.0f}" for i, f in enumerate(FEATURES)))
    return lab_conf, conf


def main():
    print("=== E4 프로세스 지표: 정책군별 요약 (공통 상대 AVA×2, 표준 env) ===")
    fams = {
        "표준 학습 (std, 5시드)": family("std_sp_full_s"),
        "ablation 학습 (abl, 5시드)": family("abl_sp_full_s"),
        "전이 (abl→std 파인튜닝)": load_cell("transfer_abl2std_s0"),
        "BC+PPO": load_cell("bcppo_s0"),
    }
    arrs = {k: describe(k, v) for k, v in fams.items()}
    if arrs["표준 학습 (std, 5시드)"] is not None and arrs["ablation 학습 (abl, 5시드)"] is not None:
        contrast(arrs["표준 학습 (std, 5시드)"], arrs["ablation 학습 (abl, 5시드)"], "std", "abl")

    std_games = fams["표준 학습 (std, 5시드)"]
    abl_games = fams["ablation 학습 (abl, 5시드)"]
    if std_games:
        archetypes(std_games + abl_games, "std+abl 합동")

    # role selection mix (game-level counts, agent-under-test seat mixed in)
    print("\n역할 선택 분포 (게임당 평균 횟수, 전 좌석 합산):")
    for name, games in (("std", std_games), ("abl", abl_games)):
        if not games:
            continue
        agg = defaultdict(float)
        for g in games:
            for r, c in g["roles"].items():
                agg[r] += c
        tot = sum(agg.values())
        print(f"  {name:4s} " + " ".join(
            f"{r[:5]}={100*agg[r]/tot:4.1f}%" for r in sorted(agg, key=lambda x: -agg[x])[:6]))


if __name__ == "__main__":
    main()
