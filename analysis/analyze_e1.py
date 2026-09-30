"""
analyze_e1.py — E1 confirmatory analysis (A1, locked db7d77e).

H1a (truncation): MCTS win share at depth {100, 200, inf}, sims=200 —
pairwise two-proportion tests + VP-margin Welch.
H1b (budget trend, PRIMARY): per-game VP margin (PPO − MCTS) regressed on
log2(sims) over {50, 100, 200, 800} at depth=inf, cluster-robust by deck;
co-primary: logistic slope of PPO win indicator (implemented as a linear
probability model with deck-cluster bootstrap — statsmodels is not
installed; scipy-only environment).
Gate rule (sims=3200): Wilson upper bound of PPO share at (800,inf) < 0.75
OR trend CI excludes 0 with extrapolated 0.5-crossing <= 12,800 sims.
Monotonicity anchor: MCTS-vs-2xAVA at {50, 800}.

Usage: venv/bin/python analyze_e1.py   (safe on partial data; run anytime)
"""

import glob
import json
import math
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results/rerun_20260804/e1_mcts_study")

BUDGET_CELLS = {50: "b50_dNone", 100: "b100_dNone", 200: "d200None",
                800: "b800_dNone", 3200: "b3200_dNone"}
DEPTH_CELLS = {100: "anchor", 200: "d200", 10**9: "d200None"}
GATE_BUDGET = 3200          # added by the preregistered gate rule, not by A1


def load_games(cell):
    """per-game records: (deck, ppo_win, mcts_win, vp_margin ppo−mcts)."""
    out = []
    for gl in sorted(glob.glob(f"{BASE}/{cell}/shard_*/games_*.jsonl")):
        for line in open(gl):
            g = json.loads(line)
            if g.get("type") != "game":
                continue
            vp = [None] * 3
            for seat, a in enumerate(g["seating"]):
                vp[a] = g["total_vp_seat"][seat]
            winners = set(g["winners_agent"])
            out.append({"deck": g["env_seed"], "ppo_w": 1.0 if 0 in winners else 0.0,
                        "mcts_w": 1.0 if 1 in winners else 0.0,
                        "margin": vp[0] - vp[1]})
    return out


def wilson(w, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    m = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return (max(0.0, c - m), min(1.0, c + m))


def cluster_ols(x, y, clusters, n_boot=10000, seed=0):
    """slope, intercept, cluster-bootstrap 95% CI + p(two-sided) for slope."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    uniq = sorted(set(clusters))
    idx = {c: np.where(np.asarray(clusters) == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[c] for c in pick])
        if len(set(x[ii])) < 2:
            continue
        slopes.append(np.polyfit(x[ii], y[ii], 1)[0])
    slopes = np.array(slopes)
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    p = 2 * min((slopes <= 0).mean(), (slopes >= 0).mean())
    return b, a, (lo, hi), p


def cluster_poly2(x, y, clusters, n_boot=5000, seed=0):
    """Quadratic coefficient with deck-cluster bootstrap CI (curvature test)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    q = np.polyfit(x, y, 2)[0]
    uniq = sorted(set(clusters))
    idx = {c: np.where(np.asarray(clusters) == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    qs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[c] for c in pick])
        if len(set(x[ii])) >= 3:
            qs.append(np.polyfit(x[ii], y[ii], 2)[0])
    qs = np.array(qs)
    return q, tuple(np.percentile(qs, [2.5, 97.5])), 2 * min((qs <= 0).mean(), (qs >= 0).mean())


def main():
    print("=== E1 depth axis (sims=200) — H1a ===")
    depth_data = {}
    for depth, cell in DEPTH_CELLS.items():
        gs = load_games(cell)
        if not gs:
            print(f"  depth={depth}: no data yet ({cell})")
            continue
        n = len(gs)
        mw = sum(g["mcts_w"] for g in gs)
        pw = sum(g["ppo_w"] for g in gs)
        mg = np.array([g["margin"] for g in gs])
        depth_data[depth] = (gs, mw, n)
        lab = "inf" if depth >= 10**9 else depth
        print(f"  depth={lab:>4}: n={n:3d} MCTS={mw/n:.3f} {wilson(mw, n)} "
              f"PPO={pw/n:.3f} margin={mg.mean():+.2f}±{1.96*mg.std()/len(mg)**.5:.2f}")
    ds = sorted(depth_data)
    for i in range(len(ds) - 1):
        (g1, w1, n1), (g2, w2, n2) = depth_data[ds[i]], depth_data[ds[i + 1]]
        z = (w2 / n2 - w1 / n1) / math.sqrt(
            max(1e-12, (w1 + w2) / (n1 + n2) * (1 - (w1 + w2) / (n1 + n2)) * (1 / n1 + 1 / n2)))
        m1 = [g["margin"] for g in g1]
        m2 = [g["margin"] for g in g2]
        t = stats.ttest_ind(m2, m1, equal_var=False)
        l1 = "inf" if ds[i + 1] >= 10**9 else ds[i + 1]
        print(f"  contrast depth {ds[i]}→{l1}: Δmcts_share z={z:+.2f} "
              f"| margin Welch t={t.statistic:+.2f} p={t.pvalue:.4f}")

    print("\n=== E1 budget axis (depth=inf) — H1b PRIMARY ===")
    xs, ys_m, ys_w, decks = [], [], [], []
    for sims, cell in sorted(BUDGET_CELLS.items()):
        gs = load_games(cell)
        if not gs:
            print(f"  sims={sims}: no data yet ({cell})")
            continue
        n = len(gs)
        pw = sum(g["ppo_w"] for g in gs)
        mg = np.array([g["margin"] for g in gs])
        print(f"  sims={sims:4d}: n={n:3d} PPO={pw/n:.3f} {wilson(pw, n)} "
              f"margin={mg.mean():+.2f}")
        for g in gs:
            xs.append(math.log2(sims))
            ys_m.append(g["margin"])
            ys_w.append(g["ppo_w"])
            decks.append(f"{sims}_{g['deck']}")
    # The registered primary endpoint is the slope over the REGISTERED budget
    # range {50..800}. The gate cell (3200) was added by the preregistered
    # gate rule and is reported separately — folding it into the primary fit
    # would silently change the registered statistic (-7.17 -> -6.01).
    reg = [i for i, x in enumerate(xs) if x <= math.log2(GATE_BUDGET) - 1e-9]
    if len(set(xs[i] for i in reg)) >= 3:
        xr = [xs[i] for i in reg]
        mr = [ys_m[i] for i in reg]
        wr_ = [ys_w[i] for i in reg]
        dr = [decks[i] for i in reg]
        b, a, ci, p = cluster_ols(xr, mr, dr)
        print(f"  [primary endpoint, registered range 50-800] margin ~ log2(sims): "
              f"slope={b:+.3f} VP/doubling CI95=({ci[0]:+.3f},{ci[1]:+.3f}) p_boot={p:.4g}")
        bw, aw, ciw, pw_ = cluster_ols(xr, wr_, dr)
        print(f"  [co-primary] P(PPO win) ~ log2(sims): slope={bw:+.4f}/doubling "
              f"CI95=({ciw[0]:+.4f},{ciw[1]:+.4f}) p_boot={pw_:.4g}")
        if bw < 0 and ciw[1] < 0:
            p_at = lambda s: aw + bw * math.log2(s)
            if p_at(800) > 0.5:
                cross = 2 ** ((0.5 - aw) / bw)
                print(f"  extrapolated 0.5-crossing ≈ sims {cross:,.0f}")

    # Gate-extended fit (descriptive): does the trend bend once the gate cell
    # is included? A positive quadratic means diminishing returns to search.
    if len(set(xs)) >= 4:
        b_all, _, ci_all, _ = cluster_ols(xs, ys_m, decks)
        q2, ci_q, p_q = cluster_poly2(xs, ys_m, decks)
        print(f"  [extended range 50-3200, descriptive] linear slope={b_all:+.3f} "
              f"CI95=({ci_all[0]:+.3f},{ci_all[1]:+.3f}) | "
              f"quadratic term={q2:+.3f} CI95=({ci_q[0]:+.3f},{ci_q[1]:+.3f}) p_boot={p_q:.4g}")
        ks = sorted(BUDGET_CELLS)
        seg = []
        for i in range(len(ks) - 1):
            mi = np.mean([ys_m[j] for j in range(len(xs)) if abs(xs[j] - math.log2(ks[i])) < 1e-9])
            mj = np.mean([ys_m[j] for j in range(len(xs)) if abs(xs[j] - math.log2(ks[i + 1])) < 1e-9])
            seg.append(f"{ks[i]}→{ks[i+1]}:{(mj-mi)/(math.log2(ks[i+1])-math.log2(ks[i])):+.2f}")
        print("  segment slopes (VP/doubling): " + "  ".join(seg))
    # gate check
    gs800 = load_games(BUDGET_CELLS[800])
    if gs800:
        n = len(gs800)
        pw = sum(g["ppo_w"] for g in gs800)
        up = wilson(pw, n)[1]
        print(f"\n  GATE(3200): PPO(800,inf) Wilson upper={up:.3f} → "
              f"{'FIRE (< 0.75)' if up < 0.75 else 'no fire'}")

    print("\n=== monotonicity anchor (MCTS vs 2×AVA, depth=inf) ===")
    for cell, sims in (("mono50", 50), ("mono800", 800)):
        fs = sorted(glob.glob(f"{BASE}/{cell}/shard_*/eval_*.json"))
        if not fs:
            print(f"  sims={sims}: no data yet")
            continue
        n_tot, w = 0, 0.0
        for p_ in fs:
            r = json.load(open(p_))
            n_tot += r["n_games"]
            w += r["win_rates"][0] * r["n_games"]
        print(f"  sims={sims:4d}: MCTS={w/n_tot:.3f} {wilson(w, n_tot)} (n={n_tot})")

    print("\n=== diagnosis cells (200,100) ===")
    for cell in ("anchor", "leaf_margin", "leaf_avah", "pimc5", "sampled"):
        fs = sorted(glob.glob(f"{BASE}/{cell}/shard_*/eval_*.json"))
        if not fs:
            print(f"  {cell:12s}: no data yet")
            continue
        n_tot = 0
        wr = np.zeros(3)
        for p_ in fs:
            r = json.load(open(p_))
            n_tot += r["n_games"]
            wr += np.array(r["win_rates"]) * r["n_games"]
        print(f"  {cell:12s}: n={n_tot:3d} PPO/MCTS/AVA = "
              + "/".join(f"{x/n_tot:.3f}" for x in wr))


if __name__ == "__main__":
    main()
