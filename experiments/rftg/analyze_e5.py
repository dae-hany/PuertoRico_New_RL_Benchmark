#!/usr/bin/env python3
"""E5 analysis (PROTOCOL_RFTG.md section 5). Reads evaluation files and
training logs; plays no game.

A game that reached the limit of 100 rounds has an unknown win indicator. Every
win rate is therefore a pair of bounds: the unknown indicators set to 0 and to
1. A difference a - b has the bounds lower(a) - upper(b) and upper(a) -
lower(b). The outer interval is the 2.5th percentile of the lower bound and the
97.5th percentile of the upper bound over the bootstrap replicates.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training_conditions"))
import stats  # noqa: E402

RES = HERE.parents[1] / "results" / "rftg"
CONDITIONS = {0: "standard", 1: "other_phase", 2: "own_phase", 3: "random_phase"}
MODES = {0: "intact", 1: "other_phase", 2: "own_phase", 3: "random_phase"}
SEEDS = 8
CONTRASTS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
CHECKPOINTS = list(range(2500, 25001, 2500))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, first, n_seeds, modes):
    """-> lower, upper [mode, seed] (mean of the two seats), counts."""
    lo = np.zeros((len(modes), n_seeds))
    hi = np.zeros((len(modes), n_seeds))
    seen = np.zeros((len(modes), n_seeds))
    info = {m: {"unfinished": 0, "changed": 0, "replaced": 0, "calls": 0, "games": 0,
                "rounds": 0, "margin_finished": 0.0, "finished": 0} for m in modes}
    for line in open(path):
        r = json.loads(line)
        m = modes.index(r["mode_id"])
        s = r["seed"] - first
        f = r["final_focal"]
        d = info[r["mode_id"]]
        d["games"] += 1
        d["rounds"] += r["rounds"]
        d["calls"] += sum(r["calls"])
        d["replaced"] += sum(r["replaced"])
        d["changed"] += sum(r["changed"])
        if r["natural_terminal"]:
            w = r["winners"][f]
            lo[m, s] += w / 2
            hi[m, s] += w / 2
            d["finished"] += 1
            d["margin_finished"] += r["vp"][f] - r["vp"][1 - f]
        else:
            hi[m, s] += 0.5
            d["unfinished"] += 1
        seen[m, s] += 1
    assert (seen == 2).all(), path
    return lo, hi, info


def bounds(lo, hi, lo_rep, hi_rep):
    return {"lower": float(lo), "upper": float(hi),
            "outer95": [float(np.percentile(lo_rep, 2.5)), float(np.percentile(hi_rep, 97.5))]}


def main():
    partial = "--partial" in sys.argv
    rng = np.random.default_rng(stats.RNG_SEED)
    out = {"replicates": stats.REPLICATES, "rng_seed": stats.RNG_SEED,
           "units": "training seeds resampled within condition; evaluation seeds "
                    "resampled jointly over conditions and modes",
           "input_sha256": {}}
    modes = list(MODES)
    n = 128
    w = stats.cluster_weights(rng, n, stats.REPLICATES)          # [rep, seed]
    wn = w / w.sum(axis=1, keepdims=True)
    draws = {c: stats.seed_indices(rng, SEEDS, stats.REPLICATES) for c in CONDITIONS}
    reps = np.arange(stats.REPLICATES)

    data, summary = {}, {}
    for c in CONDITIONS:
        runs = []
        for k in range(SEEDS):
            path = RES / "eval_final" / f"c{c}_s{k}.jsonl"
            if not path.exists():
                break
            out["input_sha256"][path.name] = sha(path)
            runs.append(load(path, 20267000, n, modes))
        if len(runs) != SEEDS:
            if partial:
                continue
            raise RuntimeError(f"condition {c}: {len(runs)} of {SEEDS} evaluations")
        lo = np.stack([r[0] for r in runs])          # [run, mode, seed]
        hi = np.stack([r[1] for r in runs])
        data[c] = (lo, hi)
        summary[c] = {}
        for mi, m in enumerate(modes):
            agg = {k2: sum(r[2][m][k2] for r in runs) for k2 in runs[0][2][m]}
            summary[c][m] = {
                "unfinished_games": agg["unfinished"], "games": agg["games"],
                "rounds_per_game": agg["rounds"] / agg["games"],
                "calls_per_game": agg["calls"] / agg["games"],
                "replaced_per_game": agg["replaced"] / agg["games"],
                "changed_per_game": agg["changed"] / agg["games"],
                "margin_finished_games": agg["margin_finished"] / max(1, agg["finished"]),
                "per_run": [{"lower": float(lo[k, mi].mean()), "upper": float(hi[k, mi].mean())}
                            for k in range(SEEDS)]}

    def replicate(c, mi):
        lo, hi = data[c]
        lr = lo[:, mi, :] @ wn.T                     # [run, rep]
        hr = hi[:, mi, :] @ wn.T
        idx = draws[c]
        return (lr[idx, reps[:, None]].mean(axis=1), hr[idx, reps[:, None]].mean(axis=1))

    out["cells"], out["losses"], out["contrasts"] = {}, {}, {}
    rep = {}
    for c in data:
        name = CONDITIONS[c]
        out["cells"][name] = {}
        for mi, m in enumerate(modes):
            lo, hi = data[c]
            rep[(c, m)] = replicate(c, mi)
            out["cells"][name][MODES[m]] = {
                "win": bounds(lo[:, mi].mean(), hi[:, mi].mean(), *rep[(c, m)]),
                **summary[c][m]}
        out["losses"][name] = {}
        for m in modes[1:]:
            a, b = out["cells"][name]["intact"]["win"], out["cells"][name][MODES[m]]["win"]
            out["losses"][name][MODES[m]] = bounds(
                a["lower"] - b["upper"], a["upper"] - b["lower"],
                rep[(c, 0)][0] - rep[(c, m)][1], rep[(c, 0)][1] - rep[(c, m)][0])
    for a, b in CONTRASTS:
        if a in data and b in data:
            key = f"{CONDITIONS[a]}__minus__{CONDITIONS[b]}"
            out["contrasts"][key] = {}
            for m in modes:
                x, y = out["cells"][CONDITIONS[a]][MODES[m]]["win"], \
                    out["cells"][CONDITIONS[b]][MODES[m]]["win"]
                out["contrasts"][key][MODES[m]] = bounds(
                    x["lower"] - y["upper"], x["upper"] - y["lower"],
                    rep[(a, m)][0] - rep[(b, m)][1], rep[(a, m)][1] - rep[(b, m)][0])

    path = RES / "eval_final" / "engine.jsonl"
    if path.exists():
        out["input_sha256"][path.name] = sha(path)
        lo, hi, info = load(path, 20267000, n, modes)
        out["engine"] = {}
        for mi, m in enumerate(modes):
            out["engine"][MODES[m]] = {
                "win": bounds(lo[mi].mean(), hi[mi].mean(), wn @ lo[mi], wn @ hi[mi]),
                "unfinished_games": info[m]["unfinished"],
                "changed_per_game": info[m]["changed"] / info[m]["games"]}

    # learning curves, intact evaluation on 64 other seeds
    n2 = 64
    w2 = stats.cluster_weights(rng, n2, stats.REPLICATES)
    w2 = w2 / w2.sum(axis=1, keepdims=True)
    out["curves"] = {}
    for c in CONDITIONS:
        points = []
        for g in CHECKPOINTS:
            files = [RES / "eval_curve" / f"c{c}_s{k}_g{g:05d}.jsonl" for k in range(SEEDS)]
            if not all(f.exists() for f in files):
                break
            runs = [load(f, 20268000, n2, [0]) for f in files]
            lo = np.stack([r[0][0] for r in runs])       # [run, seed]
            hi = np.stack([r[1][0] for r in runs])
            idx = draws[c]
            lr = (lo @ w2.T)[idx, reps[:, None]].mean(axis=1)
            hr = (hi @ w2.T)[idx, reps[:, None]].mean(axis=1)
            points.append({"games": g, "win": bounds(lo.mean(), hi.mean(), lr, hr),
                           "unfinished_games": sum(r[2][0]["unfinished"] for r in runs)})
        if points:
            out["curves"][CONDITIONS[c]] = points

    # statistics of the training games
    out["training"] = {}
    for c in CONDITIONS:
        rows = []
        for k in range(SEEDS):
            d = RES / "train" / f"c{c}_s{k}"
            if not (d / "DONE").exists():
                continue
            log = list(csv.DictReader(open(d / "log.csv")))
            last = log[-1]
            games = 2500
            rows.append({
                "natural_share_last": float(last["natural"]) / games,
                "rounds_last": float(last["rounds"]) / games,
                "vp_winner_last": float(last["vp_winner"]) / games,
                "calls_per_game_last": (float(last["calls_own"]) + float(last["calls_other"])) / games,
                "replaced_per_game_last": (float(last["replaced_own"])
                                           + float(last["replaced_other"])) / games,
                "changed_per_game_last": (float(last["changed_own"])
                                          + float(last["changed_other"])) / games,
                "natural_share_all": sum(float(r["natural"]) for r in log) / 25000,
                "elapsed_h": float(last["elapsed_s"]) / 3600})
        if rows:
            out["training"][CONDITIONS[c]] = {
                "runs": len(rows),
                "mean": {k2: float(np.mean([r[k2] for r in rows])) for k2 in rows[0]},
                "per_run": rows}

    dest = HERE.parents[1] / "results" / "rftg"
    dest.mkdir(parents=True, exist_ok=True)
    name = "rftg_training_partial.json" if partial else "rftg_training.json"
    (dest / name).write_text(json.dumps(out, indent=1) + "\n")
    for cname, cells in out["cells"].items():
        print(cname, {m: (round(v["win"]["lower"], 3), round(v["win"]["upper"], 3),
                          [round(x, 3) for x in v["win"]["outer95"]]) for m, v in cells.items()})
    for key, v in out["contrasts"].items():
        print(key, (round(v["intact"]["lower"], 3), round(v["intact"]["upper"], 3)),
              [round(x, 3) for x in v["intact"]["outer95"]])
    if "engine" in out:
        print("engine", {m: (round(v["win"]["lower"], 3), round(v["win"]["upper"], 3))
                         for m, v in out["engine"].items()})


if __name__ == "__main__":
    main()
