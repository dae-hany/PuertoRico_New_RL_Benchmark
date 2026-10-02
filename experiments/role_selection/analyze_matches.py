#!/usr/bin/env python3
"""Analysis of the match evaluations (PROTOCOL.md B6, C, D).

  analyze_matches.py rs        RS learners against the primary and secondary opponents
  analyze_matches.py ladder    every policy group against the four opponent pairs
  analyze_matches.py selector  rollout-based selectors

Group win rates are means over policies of per-policy means over games.
Bootstrap: decks resampled with multinomial weights (shared by every group
and opponent), policy seeds resampled within each group.
"""
from __future__ import annotations

import json
import math
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rc_common as C  # noqa: E402

MEAS = Path(__file__).resolve().parent
REPLICATES = 20000


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def load_rows(folder: Path, label: str, opp: str):
    path = folder / f"{label}__{opp}.json"
    return json.loads(path.read_text())["rows"] if path.exists() else None


def per_deck(rows, decks, key="win"):
    """Mean of `key` per deck (six seatings), aligned with `decks`."""
    acc = defaultdict(list)
    for r in rows:
        if r[key] is not None:
            acc[r["deck"]].append(r[key])
    return np.array([np.mean(acc[d]) for d in decks])


def distinct(rows):
    seen = {}
    for r in rows:
        if r["win"] is not None:
            seen[(r["deck"], r["trace_sha256"])] = r["win"]
    return sum(seen.values()), len(seen)


class DeckBoot:
    def __init__(self, n_decks, seed, size=REPLICATES):
        rng = np.random.default_rng(seed)
        self.w = rng.multinomial(n_decks, np.full(n_decks, 1.0 / n_decks), size=size).astype(float)
        self.seed = seed
        self.size = size

    def group(self, name, X):
        """X [P, decks] per-deck means; returns point and replicates."""
        per = X @ self.w.T / self.w.sum(1)                      # [P, B]
        rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
        pd = rng.integers(0, X.shape[0], size=(self.size, X.shape[0]))
        reps = per[pd, np.arange(self.size)[:, None]].mean(1)
        return float(X.mean()), reps


def summ(point, reps, two_sided=False):
    lo, hi = np.percentile(reps, [2.5, 97.5])
    out = {"estimate": float(point), "ci95": [float(lo), float(hi)]}
    if two_sided:
        b = len(reps)
        out["p_two_sided"] = float(min(1.0, 2 * min((1 + np.sum(reps <= 0)) / (1 + b),
                                                    (1 + np.sum(reps >= 0)) / (1 + b))))
    return out


def group_table(folder, groups, opponents, decks, seed, contrasts, primary=None,
                exclude=None):
    boot = DeckBoot(len(decks), seed)
    out = {"groups": {}, "contrasts": {}, "policies": {}}
    for opp in opponents:
        cache = {}
        for g, labels in groups.items():
            rows = {l: load_rows(folder, l, opp) for l in labels}
            if any(v is None for v in rows.values()):
                continue
            for key in ("win", "vp_margin"):
                X = np.stack([per_deck(rows[l], decks, key) for l in labels])
                cache[(g, key)] = boot.group(f"{g}|{opp}|{key}", X)
                out["groups"].setdefault(opp, {}).setdefault(g, {})[key] = summ(*cache[(g, key)])
            for l in labels:
                k, n = distinct(rows[l])
                wins = [r["win"] for r in rows[l] if r["win"] is not None]
                out["policies"].setdefault(opp, {})[l] = {
                    "win": float(np.mean(wins)), "games": len(rows[l]),
                    "unfinished": sum(r["win"] is None for r in rows[l]),
                    "distinct_games": n, "wilson95_distinct": wilson(k, n)}
            if exclude and g in exclude and opp in exclude[g]["opponents"]:
                keep = [l for l in labels if l not in exclude[g]["labels"]]
                X = np.stack([per_deck(rows[l], decks, "win") for l in keep])
                out["groups"][opp][g]["win_without_" + "_".join(exclude[g]["labels"])] = summ(
                    *boot.group(f"{g}|{opp}|win|excl", X))
        for g1, g2 in contrasts:
            if (g1, "win") not in cache or (g2, "win") not in cache:
                continue
            e = {}
            for key in ("win", "vp_margin"):
                p1, r1 = cache[(g1, key)]
                p2, r2 = cache[(g2, key)]
                e[key] = summ(p1 - p2, r1 - r2, two_sided=(primary == (g1, g2, opp) and key == "win"))
            out["contrasts"].setdefault(opp, {})[f"{g1}__minus__{g2}"] = e
    return out


def rs():
    pilot = json.loads((MEAS / "rs_training" / "PILOT.json").read_text())
    primary_opp = "F2" if pilot["opponents"] == "sppo0" else "AVA2"
    decks = list(range(20266000, 20266166))
    groups = {f"rs_{c}": [f"rs_{c}_s{k}" for k in range(8)] for c in ("S", "D", "Rnd")}
    groups["ref_sppo0"] = ["ref_sppo0"]
    groups["ref_random_roles"] = ["ref_random_roles"]
    opps = ["F2", "AVA2", "O1", "O2", "O3", "O4"]
    contrasts = [("rs_S", "rs_D"), ("rs_Rnd", "rs_D"), ("rs_S", "rs_Rnd")]
    res = group_table(MEAS / "rs_training" / "eval", groups, opps, decks, 20261012,
                      contrasts, primary=("rs_S", "rs_D", primary_opp))
    res["primary_opponents"] = primary_opp
    (MEAS / "rs_training" / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["contrasts"].get(primary_opp, {}), indent=1))


def ladder():
    decks = list(range(20266000, 20266166))
    groups = {g: [f"{g}_s{k}" for k in range(5)] for g in (
        "new_standard", "new_selector_only", "new_nonselector_default",
        "new_ownphase_default", "new_random_phase", "arch_standard", "arch_selector_only")}
    groups.update({f"rs_{c}": [f"rs_{c}_s{k}" for k in range(8)] for c in ("S", "D", "Rnd")})
    contrasts = [("new_standard", "new_selector_only"), ("new_standard", "new_nonselector_default"),
                 ("new_nonselector_default", "new_ownphase_default"),
                 ("new_nonselector_default", "new_random_phase"),
                 ("arch_standard", "arch_selector_only"), ("rs_S", "rs_D")]
    exclude = {"arch_standard": {"labels": ["arch_standard_s0"], "opponents": ["O1", "O2", "O3"]}}
    res = group_table(MEAS / "opponent_ladder" / "results", groups, ["O1", "O2", "O3", "O4"],
                      decks, 20261014, contrasts, exclude=exclude)
    (MEAS / "opponent_ladder" / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({o: {g: v["win"]["estimate"] for g, v in gs.items()}
                      for o, gs in res["groups"].items()}, indent=1))


def selector():
    rows = [json.loads(l) for l in open(MEAS / "rollout_selector" / "results" / "games.jsonl")]
    by = {(r["branch"], r["deck"], r["seat"]): r for r in rows}
    decks = sorted({r["deck"] for r in rows})
    branches = sorted({r["branch"] for r in rows})
    out = {"branches": {}, "differences": {}, "games_per_branch": {}}
    rng = np.random.default_rng(20261013)
    w = rng.multinomial(len(decks), np.full(len(decks), 1.0 / len(decks)), size=REPLICATES).astype(float)

    def deck_means(b, key):
        return np.array([np.mean([by[(b, d, s)][key] for s in range(3)]) for d in decks])

    for b in branches:
        out["games_per_branch"][b] = sum(1 for r in rows if r["branch"] == b)
        for key in ("win", "vp_margin_best"):
            x = deck_means(b, key)
            out["branches"].setdefault(b, {})[key] = summ(x.mean(), w @ x / w.sum(1))
    for b in ("A", "D1"):
        if b in branches and "S" in branches:
            for key in ("win", "vp_margin_best"):
                x = deck_means("S", key) - deck_means(b, key)
                out["differences"].setdefault(f"S_minus_{b}", {})[key] = summ(x.mean(), w @ x / w.sum(1))
    (MEAS / "rollout_selector" / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"rs": rs, "ladder": ladder, "selector": selector}[sys.argv[1]]()
