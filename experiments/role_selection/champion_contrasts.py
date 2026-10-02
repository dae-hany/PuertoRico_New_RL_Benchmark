#!/usr/bin/env python3
"""Exploratory contrasts of the training conditions against two copies of
SP-PPO-0 (DEVIATIONS.md D9, RESTRUCTURE_PLAN.md §4.2), for the panel that
shows how the order of N, O, and R depends on the opponent.

The games are the existing champion-profile evaluations of the training-
condition experiment (results/training_conditions/eval_champion,
128 decks, six seatings, greedy). The bootstrap is that of the intermediate
opponents (analyze_matches.py ladder): decks resampled with multinomial
weights shared by every group, policy seeds resampled within each group,
20,000 replicates, seed 20261014.

    python champion_contrasts.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

MEAS = Path(__file__).resolve().parent
sys.path.insert(0, str(MEAS))
import analyze_matches as M  # noqa: E402
import rc_common as C  # noqa: E402
import common  # noqa: E402

EVAL = C.ROOT / "results" / "training_conditions" / "eval_champion"
OUT = MEAS / "opponent_ladder" / "champion_contrasts.json"
GROUPS = ["new_standard", "new_selector_only", "new_nonselector_default",
          "new_ownphase_default", "new_random_phase"]
CONTRASTS = [("new_standard", "new_selector_only"), ("new_standard", "new_nonselector_default"),
             ("new_nonselector_default", "new_ownphase_default"),
             ("new_nonselector_default", "new_random_phase")]


def rows_of(label):
    path = EVAL / f"{label}__champion__intact_d1.json"
    d = json.loads(path.read_text())
    assert d["profile"] == "champion" and d["mode"] == "intact" and d["default"] == "d1"
    return [dict(r, deck=r["deck_seed"]) for r in d["rows"]], path


def main():
    labels = {g: [f"{g}_s{k}" for k in range(5)] for g in GROUPS}
    rows, sha = {}, {}
    for g in GROUPS:
        for l in labels[g]:
            rows[l], path = rows_of(l)
            sha[str(path.relative_to(C.ROOT))] = common.sha256_file(path)
    decks = sorted({r["deck"] for rs in rows.values() for r in rs})
    unfinished = sum(r["win"] is None for rs in rows.values() for r in rs)
    for l, rs in rows.items():
        assert len(rs) == 6 * len(decks), (l, len(rs))
    boot = M.DeckBoot(len(decks), 20261014)
    out = {"opponent": "two copies of SP-PPO-0 (champion profile)", "decks": len(decks),
           "games_per_policy": 6 * len(decks), "unfinished_games": unfinished,
           "replicates": M.REPLICATES, "rng_seed": 20261014,
           "status": "exploratory, computed after the results (DEVIATIONS.md D9)",
           "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                      cwd=MEAS).stdout.strip(),
           "script_sha256": common.sha256_file(Path(__file__)), "input_sha256": sha,
           "groups": {}, "contrasts": {}}
    cache = {}
    for g in GROUPS:
        X = np.stack([M.per_deck(rows[l], decks, "win") for l in labels[g]])
        cache[g] = boot.group(f"{g}|champion|win", X)
        out["groups"][g] = {"win": M.summ(*cache[g])}
    for g1, g2 in CONTRASTS:
        p1, r1 = cache[g1]
        p2, r2 = cache[g2]
        out["contrasts"][f"{g1}__minus__{g2}"] = {"win": M.summ(p1 - p2, r1 - r2)}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for g, v in out["groups"].items():
        print(f"{g}: {v['win']['estimate']:.4f}")
    for k, v in out["contrasts"].items():
        e = v["win"]
        print(f"{k}: {e['estimate']:+.4f} [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]")
    print(f"unfinished {unfinished}; wrote {OUT}")


if __name__ == "__main__":
    main()
