#!/usr/bin/env python3
"""
analyze_outcomes.py — rank-level outcome analysis across all Protocol-v2 game
logs (advisor feedback 2026-08-08, items 2 and 3).

Win rate answers "who wins"; in a 3-player game it hides how good second place
is and by how much a losing agent loses. Per-game logs record every seat's VP,
so for each matchup this script reports, per agent token:
  - rank distribution P(1st / 2nd / 3rd)   (ties: shared firsts, as in reward)
  - mean VP margin  (own VP − mean of others)
  - mean VP gap to the winner when NOT first ("loss gap")
It then pools matchups to measure how tightly the win-rate margin and the VP
margin agree (advisor item 3: VP is auxiliary; empirically they should
correlate strongly, and residual matchups flag denial-style play).

Read-only; safe to run alongside training. Usage:
  venv/bin/python analyze_outcomes.py [--json out.json]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results/rerun_20260804")

# matchup label -> glob for its game logs (dirs already on disk; read-only)
SOURCES = {
    # round robin v2
    "rr:ppo_vs_ava2":      f"{R}/roundrobin_v2/ppo_vs_ava2/games_*.jsonl",
    "rr:ppo_vs_bc2":       f"{R}/roundrobin_v2/ppo_vs_bc2/games_*.jsonl",
    "rr:bc_vs_ava2":       f"{R}/roundrobin_v2/bc_vs_ava2/games_*.jsonl",
    "rr:ppo_vs_ablppo":    f"{R}/roundrobin_v2/ppo_vs_ablppo/games_*.jsonl",
    # E1 budget cells (ppo+mcts+ava)
    "e1:sims50":           f"{R}/e1_mcts_study/b50_dNone/shard_*/games_*.jsonl",
    "e1:sims100":          f"{R}/e1_mcts_study/b100_dNone/shard_*/games_*.jsonl",
    "e1:sims200":          f"{R}/e1_mcts_study/d200None/shard_*/games_*.jsonl",
    "e1:sims800":          f"{R}/e1_mcts_study/b800_dNone/shard_*/games_*.jsonl",
    "e1:sims3200":         f"{R}/e1_mcts_study/b3200_dNone/shard_*/games_*.jsonl",
    # E5 BR gap
    "e5:br_s0_vs_champ2":  f"{R}/br_ft_s0/br_gap_eval/games_*.jsonl",
    "e5:br_s1_vs_champ2":  f"{R}/br_ft_s1/br_gap_eval/games_*.jsonl",
    # transfer / bc warm start finals
    "e2:transfer_final":   f"{R}/transfer_abl2std_s0/eval_final/games_*.jsonl",
    "e2:bcppo_final":      f"{R}/bcppo_s0/eval_final/games_*.jsonl",
}
# E2 common-opponent cells: focal PPO (seat token 'ppo') vs AVA x2, 5 seeds each
for stage in (1, 2, 3):
    for arm in ("std", "abl"):
        pat = (f"{R}/e2_{arm}_stage{stage}_s*/eval_common_ava/games_*.jsonl"
               if stage != 3 else
               f"{R}/{arm}_sp_full_s*/eval_common_ava/games_*.jsonl")
        SOURCES[f"e2:stage{stage}_{arm}"] = pat


def read_games(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            d = json.loads(line)
            if d.get("type") == "header":
                continue
            rows.append(d)
    return rows


def matchup_stats(rows):
    """Per distinct token: rank distribution, VP margin, loss gap."""
    rank_ct = defaultdict(lambda: np.zeros(3))
    margin = defaultdict(list)
    loss_gap = defaultdict(list)
    wins = defaultdict(float)
    n = 0
    for r in rows:
        vp = np.asarray(r["total_vp_seat"], dtype=float)
        ag = r["agents_by_seat"]
        n += 1
        top = vp.max()
        order = np.argsort(-vp)  # stable; ties handled via win share below
        for rk, seat in enumerate(order):
            tok = ag[seat]
            rank_ct[tok][rk] += 1
            margin[tok].append(vp[seat] - (vp.sum() - vp[seat]) / 2)
            if vp[seat] < top:
                loss_gap[tok].append(top - vp[seat])
        # winners_seat holds SEAT indices; tie = win for every tied seat
        for seat in r["winners_seat"]:
            wins[ag[seat]] += 1.0
    out = {}
    for tok in rank_ct:
        c = rank_ct[tok]
        tot = c.sum()
        seats_per_game = tot / n  # 1 for focal, 2 for duplicated opponents
        out[tok] = {
            "n_games": n,
            "rank_dist": (c / tot).round(4).tolist(),
            "win_rate": round(wins[tok] / (n * seats_per_game), 4),
            "vp_margin": round(float(np.mean(margin[tok])), 2),
            "loss_gap": round(float(np.mean(loss_gap[tok])), 2)
            if loss_gap[tok] else None,
            "p_top2": round(float((c[0] + c[1]) / tot), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    all_stats = {}
    pooled = []  # (label, token, win_rate, vp_margin) for the wr-vp relation
    print(f"{'matchup':<24} {'token':>6} {'wr':>6} {'P(1st/2nd/3rd)':>20} "
          f"{'VPmargin':>9} {'lossGap':>8}")
    for label, pat in SOURCES.items():
        rows = read_games(pat)
        if not rows:
            print(f"{label:<24} [no game logs]")
            continue
        st = matchup_stats(rows)
        all_stats[label] = st
        for tok, s in sorted(st.items()):
            rd = "/".join(f"{x:.3f}" for x in s["rank_dist"])
            print(f"{label:<24} {tok:>6} {s['win_rate']:>6.3f} {rd:>20} "
                  f"{s['vp_margin']:>+9.2f} "
                  f"{s['loss_gap'] if s['loss_gap'] is not None else '—':>8}")
            pooled.append((label, tok, s["win_rate"], s["vp_margin"]))

    # advisor item 3: how tightly do the two scales agree across matchups?
    wr = np.array([p[2] for p in pooled])
    vm = np.array([p[3] for p in pooled])
    from scipy import stats
    pear = stats.pearsonr(wr, vm)
    spear = stats.spearmanr(wr, vm)
    print(f"\n[win rate vs VP margin, {len(pooled)} agent-matchup points]")
    print(f"  Pearson r = {pear.statistic:.3f} (p={pear.pvalue:.2e}) | "
          f"Spearman rho = {spear.statistic:.3f} (p={spear.pvalue:.2e})")
    # flag the largest residuals from the linear fit (denial-style candidates)
    b, a = np.polyfit(wr, vm, 1)
    resid = vm - (a + b * wr)
    idx = np.argsort(-np.abs(resid))[:5]
    print("  largest residuals (candidate style outliers):")
    for i in idx:
        print(f"    {pooled[i][0]:<24} {pooled[i][1]:>6}: wr={wr[i]:.3f} "
              f"margin={vm[i]:+.2f} resid={resid[i]:+.2f}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"matchups": all_stats,
                       "wr_vp_pearson": [pear.statistic, pear.pvalue],
                       "wr_vp_spearman": [spear.statistic, spear.pvalue]},
                      f, indent=2)
        print(f"\nsaved → {args.json}")


if __name__ == "__main__":
    main()
