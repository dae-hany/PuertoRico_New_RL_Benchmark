"""Registered E2 endpoint H2 (PREREGISTRATION_ADDENDUM A2), computed for the 2nd revision.

H2: the deficit in VP margin against two AVAs (standard-trained minus
ablation-trained policy, evaluated in the standard game) increases with the
curriculum stage. Registered model: mixed effects with a random seed (run)
effect and a monotone contrast. The design is balanced (5 runs per arm x
stage cell, the same number of distinct games per run), so the fixed-effect
contrast of the random-intercept model equals the contrast of run means with
the pooled between-run variance (df = 30 - 6 = 24). We compute it that way,
since statsmodels is not installed in the shared venv.

VP margin per game = VP of the PPO policy minus the mean VP of the two AVAs
(as in make_paper_tables.py). Duplicate games are dropped: with deterministic
agents, seatings that only swap the two AVAs replay the same game, so a deck
contributes three distinct games (one per seat of the PPO policy).
Contrast weights over stages 1, 2, 3: (-1, 0, +1) on the deficits.
"""
import glob, json, os
import numpy as np
from scipy import stats

R = "results/rerun_20260804"
HERE = os.path.dirname(os.path.abspath(__file__))


def run_files(stage, arm):
    pat = (f"{R}/e2_{arm}_stage{stage}_s*/eval_common_ava/games_*.jsonl" if stage != 3
           else f"{R}/{arm}_sp_full_s*/eval_common_ava/games_*.jsonl")
    return sorted(glob.glob(pat))


def run_stats(path):
    games = [json.loads(l) for l in open(path)]
    games = [g for g in games if g.get("type") != "header"]
    seen, margins, wins = set(), [], []
    for g in games:
        seat = g["agents_by_seat"].index(0) if 0 in g["agents_by_seat"] else g["seating"].index(0)
        key = (g["env_seed"], seat)
        if key in seen:
            continue
        seen.add(key)
        vp = g["total_vp_seat"]
        others = [vp[s] for s in range(3) if s != seat]
        margins.append(vp[seat] - np.mean(others))
        wins.append(1.0 if 0 in g["winners_agent"] else 0.0)
    return len(games), len(margins), float(np.mean(margins)), float(np.mean(wins))


def main():
    cells, info = {}, {}
    for st in (1, 2, 3):
        for arm in ("std", "abl"):
            rs = [run_stats(f) for f in run_files(st, arm)]
            cells[(st, arm)] = np.array([r[2] for r in rs])
            info[f"stage{st}_{arm}"] = {"n_runs": len(rs), "games_logged": [r[0] for r in rs],
                                       "distinct_games": [r[1] for r in rs],
                                       "margin_run_means": [round(r[2], 3) for r in rs],
                                       "winrate_distinct": [round(r[3], 4) for r in rs]}
    deficits = {st: cells[(st, "std")].mean() - cells[(st, "abl")].mean() for st in (1, 2, 3)}
    # pooled between-run variance across the six cells
    resid = np.concatenate([cells[k] - cells[k].mean() for k in cells])
    df = sum(len(v) for v in cells.values()) - len(cells)
    s2 = (resid ** 2).sum() / df
    w = {1: -1.0, 2: 0.0, 3: 1.0}
    L = sum(w[st] * deficits[st] for st in w)
    varL = sum(w[st] ** 2 * s2 * (1 / len(cells[(st, 'std')]) + 1 / len(cells[(st, 'abl')])) for st in w)
    t = L / np.sqrt(varL)
    p_two = 2 * stats.t.sf(abs(t), df)
    p_one_increase = stats.t.sf(t, df)
    out = {"endpoint": "H2 (A2): deficit x stage, monotone contrast (-1,0,+1)",
           "deficits_vp_margin": {f"stage{k}": round(v, 3) for k, v in deficits.items()},
           "contrast_L_stage3_minus_stage1": round(L, 3), "se": round(float(np.sqrt(varL)), 3),
           "t": round(float(t), 3), "df": df, "p_two_sided": round(float(p_two), 4),
           "p_one_sided_increase": round(float(p_one_increase), 4),
           "verdict": "rejected (no increase)" if p_one_increase >= 0.05 else "supported",
           "cells": info}
    json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1))
    for k, v in info.items():
        print(k, v["distinct_games"], v["margin_run_means"])


if __name__ == "__main__":
    main()
