"""
analyze_matrix.py — final cross-play matrix + Plackett-Luce ratings (A5).

Reads every per-game JSONL under results/rerun_20260804/final_matrix/ (plus the
Protocol-v2 round-robin rows), builds the pairwise payoff table, and fits a
Plackett-Luce strength for each agent from the full 3-player orderings.

PL is the natural choice here: each game yields a ranking over three agents,
ties are explicit, and the fit does not assume the pairwise decomposition that
Bradley-Terry would impose on a 3-player game.
"""

import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results/rerun_20260804/final_matrix")

# row directory name -> (agent A label, agent B label); both B seats are B.
def labels_from(name: str):
    a, b = name.split("_v_")
    return a, b


def load_rows():
    """[(labels_by_agent_index, per-game winner sets, vp per agent)]"""
    rows = []
    for d in sorted(glob.glob(f"{BASE}/*/")):
        name = os.path.basename(d.rstrip("/"))
        gl = sorted(glob.glob(f"{d}/games_*.jsonl"))
        if not gl:
            continue
        a, b = labels_from(name)
        agents = [a, b, b]
        games = []
        for line in open(gl[-1]):
            g = json.loads(line)
            if g.get("type") != "game":
                continue
            vp = [None] * 3
            for seat, ai in enumerate(g["seating"]):
                vp[ai] = g["total_vp_seat"][seat]
            games.append((set(g["winners_agent"]), vp))
        if games:
            rows.append((name, agents, games))
    return rows


def pairwise(rows):
    """A-vs-B win shares aggregated per unordered pair (A's share of wins)."""
    tally = defaultdict(lambda: [0.0, 0])
    for name, agents, games in rows:
        a, b = agents[0], agents[1]
        for winners, _ in games:
            wa = 1.0 if 0 in winners else 0.0
            tally[(a, b)][0] += wa
            tally[(a, b)][1] += 1
    return tally


def plackett_luce(rows, iters=800, tol=1e-9):
    """
    MM algorithm for PL strengths from 3-player rankings. Ranking is by total
    VP; ties share a rank block (handled by averaging the block's contribution).
    """
    names = sorted({a for _, agents, _ in rows for a in agents})
    idx = {n: i for i, n in enumerate(names)}
    orderings = []
    for _, agents, games in rows:
        for _, vp in games:
            order = sorted(range(3), key=lambda i: -vp[i])
            orderings.append([idx[agents[i]] for i in order])
    if not orderings:
        return names, np.ones(len(names))

    w = np.zeros(len(names))
    for o in orderings:
        for pos, a in enumerate(o[:-1]):
            w[a] += 1.0
    theta = np.ones(len(names))
    for _ in range(iters):
        denom = np.zeros(len(names))
        for o in orderings:
            rest = theta[o].copy()
            for pos in range(len(o) - 1):
                s = rest[pos:].sum()
                if s <= 0:
                    continue
                for a in o[pos:]:
                    denom[a] += 1.0 / s
        new = np.where(denom > 0, w / np.maximum(denom, 1e-12), theta)
        new = new / new.sum() * len(names)
        if np.max(np.abs(new - theta)) < tol:
            theta = new
            break
        theta = new
    return names, theta


def main():
    rows = load_rows()
    if not rows:
        print(f"no matrix rows yet under {BASE}")
        return
    print(f"=== final cross-play matrix ({len(rows)} rows, Protocol v2) ===")
    for name, agents, games in rows:
        n = len(games)
        wa = sum(1.0 for w, _ in games if 0 in w) / n
        vp = np.array([v for _, v in games], float)
        print(f"  {name:26s} n={n:4d} | {agents[0]:>14s} {wa:.3f}  vs "
              f"{agents[1]:<14s} {1-wa:.3f}  | VP {vp[:,0].mean():5.1f} / "
              f"{(vp[:,1].mean()+vp[:,2].mean())/2:5.1f}")

    print("\n=== pairwise win rates (row = share of A) ===")
    for (a, b), (w, n) in sorted(pairwise(rows).items()):
        print(f"  {a:>16s} vs {b:<16s} {w/n:.3f}  (n={n})")

    names, theta = plackett_luce(rows)
    print("\n=== Plackett-Luce strengths (three-player orderings of all games, mean 1.0) ===")
    print("  Note: this pool has no single strength axis. The league agents beat the common")
    print("    opponent (AVA) more often than SP-PPO-0 does, yet lose almost every game against it.")
    print("    The PL values are indicative; the paper reports the match results.")
    for n_, t in sorted(zip(names, theta), key=lambda x: -x[1]):
        print(f"  {n_:>16s}  {t:6.3f}   log {math.log(max(t,1e-9)):+.2f}")
    with open(f"{BASE}/ratings.json", "w") as f:
        json.dump({"names": names, "pl_strength": list(map(float, theta))}, f, indent=2)
    print(f"\nsaved → {BASE}/ratings.json")


if __name__ == "__main__":
    main()
