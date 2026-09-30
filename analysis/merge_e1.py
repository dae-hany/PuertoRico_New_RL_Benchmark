"""
merge_e1.py — Aggregate E1 shard results into per-cell summaries (A1).

Reads results/rerun_20260804/e1_mcts_study/<cell>/shard_*/eval_*.json
(+ games_*.jsonl for per-game VP margins), recomputes Wilson CIs on pooled
counts, and writes e1_mcts_study/summary.json + a console table.
Safe to run anytime; incomplete cells are reported as partial.
"""

import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results/rerun_20260804/e1_mcts_study")

EXPECTED = {  # cell -> (shards, games_total)
    "anchor": (10, 300), "d200": (25, 300), "d200None": (25, 300),
    "b50_dNone": (10, 300), "b100_dNone": (25, 300),
    "leaf_margin": (10, 300), "leaf_avah": (10, 300), "pimc5": (10, 300),
    "sampled": (10, 300),
    "band_s1": (6, 144), "band_s2": (6, 144), "band_s3": (6, 144),
    "band_s4": (6, 144),
    "mono50": (6, 144), "mono800": (24, 144), "b800_dNone": (50, 300),
}


def wilson(w, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    m = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return (max(0.0, c - m), min(1.0, c + m))


def merge_cell(cell):
    shard_jsons = sorted(glob.glob(f"{BASE}/{cell}/shard_*/eval_*.json"))
    if not shard_jsons:
        return None
    wins = None
    n_tot = 0
    vp_w = None
    ep_sum = 0.0
    elapsed = 0.0
    tokens = None
    margins = []  # per-game VP margin agent0(PPO or MCTS) - MCTS/other, from JSONL
    for p in shard_jsons:
        r = json.load(open(p))
        n = r["n_games"]
        n_tot += n
        if wins is None:
            wins = np.zeros(len(r["win_rates"]))
            vp_w = np.zeros(len(r["win_rates"]))
            tokens = r["tokens"]
        wins += np.array(r["win_rates"]) * n
        vp_w += np.array(r["mean_vp"]) * n
        ep_sum += r["mean_ep_len"] * n
        elapsed += r["elapsed_s"]
    for gl in sorted(glob.glob(f"{BASE}/{cell}/shard_*/games_*.jsonl")):
        for line in open(gl):
            g = json.loads(line)
            if g.get("type") != "game":
                continue
            vp_agent = [None] * 3
            for seat, a in enumerate(g["seating"]):
                vp_agent[a] = g["total_vp_seat"][seat]
            margins.append(vp_agent[0] - vp_agent[1])  # agent0 - agent1
    out = {
        "tokens": tokens, "n_games": n_tot,
        "shards_done": len(shard_jsons),
        "shards_expected": EXPECTED.get(cell, (None, None))[0],
        "complete": n_tot >= EXPECTED.get(cell, (0, 0))[1],
        "win_rates": list(np.round(wins / n_tot, 4)),
        "win_ci95": [wilson(int(round(w)), n_tot) for w in wins],
        "mean_vp": list(np.round(vp_w / n_tot, 2)),
        "mean_ep_len": round(ep_sum / n_tot, 1),
        "elapsed_core_h": round(elapsed / 3600, 1),
        "sec_per_game": round(elapsed / n_tot, 1),
        "vp_margin_a0_minus_a1": {
            "n": len(margins),
            "mean": float(np.mean(margins)) if margins else None,
            "se": float(np.std(margins) / len(margins) ** 0.5) if margins else None,
        },
    }
    return out


def main():
    cells = sorted(d for d in os.listdir(BASE)
                   if os.path.isdir(f"{BASE}/{d}"))
    summary = {}
    for c in cells:
        m = merge_cell(c)
        if m:
            summary[c] = m
            state = "OK " if m["complete"] else f"{m['shards_done']}/{m['shards_expected']}sh"
            wr = "/".join(f"{w:.3f}" for w in m["win_rates"])
            mg = m["vp_margin_a0_minus_a1"]
            mg_s = (f" margin={mg['mean']:+.2f}±{1.96 * mg['se']:.2f}"
                    if mg["mean"] is not None else "")
            print(f"{c:12s} [{state}] n={m['n_games']:4d} {m['tokens']} "
                  f"wr={wr}{mg_s} ({m['sec_per_game']:.0f}s/g)")
        else:
            print(f"{c:12s} [no results yet]")
    with open(f"{BASE}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved → {BASE}/summary.json")


if __name__ == "__main__":
    main()
