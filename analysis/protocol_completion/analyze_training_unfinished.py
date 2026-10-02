#!/usr/bin/env python3
"""E3 analysis: final evaluation, learning curves and training statistics
(PROTOCOL.md section 5.4). Reads evaluation files only; plays no game."""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "training_conditions"))
# D6: unfinished curve games (safety limit) are neither losses nor dropped;
# the curves are computed with them as losses (lower) and as wins (upper).
UNFIN = 1.0 if "--unfinished-as-win" in sys.argv else 0.0
import common
from common import HERE

import numpy as np

import stats

RES = common.RES
GROUPS = ["arch_standard", "arch_selector_only", "new_standard",
          "new_nonselector_default", "new_ownphase_default",
          "new_random_phase", "new_selector_only"]
NEW = GROUPS[2:]
SETTINGS = ["intact_d1", "nonselector_d1", "own_phase_d1", "random_phase_d1",
            "nonselector_d0", "random_phase_d0"]
PRIMARY = [("new_standard", "new_nonselector_default"),
           ("new_standard", "new_ownphase_default"),
           ("new_standard", "new_random_phase"),
           ("new_standard", "new_selector_only"),
           ("new_nonselector_default", "new_selector_only"),
           ("new_nonselector_default", "new_ownphase_default"),
           ("new_nonselector_default", "new_random_phase")]
SECONDARY = [("new_standard", "arch_standard"),
             ("new_selector_only", "arch_selector_only"),
             ("arch_standard", "arch_selector_only")]
COUNT_KEYS = ["calls_own", "calls_other", "replaced_own", "replaced_other",
              "changed_own", "changed_other", "role_selections"]


def read_eval(folder: Path, profile: str, lo: int, n_decks: int, partial=False):
    """-> data[group][setting] = dict of arrays [seed, deck]; inputs hashes."""
    data = defaultdict(dict)
    hashes = {}
    unfinished = 0
    for group in GROUPS:
        for setting in SETTINGS:
            cells = defaultdict(lambda: np.full((5, n_decks), np.nan))
            found = 0
            for seed in range(5):
                path = folder / f"{group}_s{seed}__{profile}__{setting}.json"
                if not path.exists():
                    continue
                found += 1
                hashes[path.name] = common.sha256_file(path)
                rows = json.loads(path.read_text())["rows"]
                acc = defaultdict(lambda: np.zeros(n_decks))
                cnt = np.zeros(n_decks)
                for r in rows:
                    d = r["deck_seed"] - lo
                    if not r["natural_terminal"]:
                        unfinished += 1
                        continue
                    cnt[d] += 1
                    acc["win"][d] += r["win"]
                    acc["share"][d] += r["win_share"]
                    acc["margin"][d] += r["vp_margin"]
                    acc["vp"][d] += r["scores"][r["focal_seat"]][0]
                    acc["steps"][d] += r["steps"]
                    acc["rounds"][d] += r["rounds"]
                    for k in COUNT_KEYS:
                        acc[k][d] += r["counts"].get(k, 0)
                assert (cnt == 6).all(), (path, cnt)
                for k, v in acc.items():
                    cells[k][seed] = v / cnt
            if found == 5:
                data[group][setting] = dict(cells)
            elif found and not partial:
                raise RuntimeError(f"incomplete cell {group} {setting}: {found}/5")
    return data, hashes, unfinished


def main():
    partial = "--partial" in sys.argv
    rng = np.random.default_rng(stats.RNG_SEED)
    out = {"replicates": stats.REPLICATES, "rng_seed": stats.RNG_SEED,
           "units": "training seeds resampled within group; decks resampled jointly; "
                    "modes of one policy stay paired"}

    # ── final evaluation against two greedy AVA ──
    lo, n = 20261000, 128
    data, hashes, unfinished = read_eval(RES / "eval_final", "ava", lo, n, partial)
    out["final"] = {"decks": n, "unfinished_games": unfinished, "input_sha256": hashes,
                    "cells": {}, "losses": {}, "contrasts": {}, "loss_contrasts": {}}
    dw = stats.cluster_weights(rng, n, stats.REPLICATES)
    draws = {g: stats.seed_indices(rng, 5, stats.REPLICATES) for g in GROUPS}
    rep = {}
    for g in data:
        out["final"]["cells"][g] = {}
        for s, cell in data[g].items():
            entry = {}
            for k, values in cell.items():
                r = stats.arm_mean_samples(values, dw, draws[g])
                rep[(g, s, k)] = r
                entry[k] = stats.summarize(values.mean(), r)
                if k in ("win", "margin"):
                    entry[k]["per_seed"] = [float(v) for v in values.mean(1)]
                    # interval of every single policy: decks resampled
                    single = values @ dw.T / dw.sum(axis=1)          # [seed, rep]
                    entry[k]["per_seed_ci95"] = [stats.interval(row) for row in single]
            out["final"]["cells"][g][s] = entry
    for g in data:
        out["final"]["losses"][g] = {}
        for s in data[g]:
            if s == "intact_d1" or "intact_d1" not in data[g]:
                continue
            for k in ("win", "margin"):
                point = data[g]["intact_d1"][k].mean() - data[g][s][k].mean()
                out["final"]["losses"][g].setdefault(s, {})[k] = stats.summarize(
                    point, rep[(g, "intact_d1", k)] - rep[(g, s, k)])
    for a, b in PRIMARY + SECONDARY:
        if a not in data or b not in data:
            continue
        key = f"{a}__minus__{b}"
        out["final"]["contrasts"][key] = {}
        out["final"]["loss_contrasts"][key] = {}
        for s in SETTINGS:
            if s not in data[a] or s not in data[b]:
                continue
            out["final"]["contrasts"][key][s] = {
                k: stats.summarize(data[a][s][k].mean() - data[b][s][k].mean(),
                                   rep[(a, s, k)] - rep[(b, s, k)])
                for k in ("win", "margin")}
            if s != "intact_d1":
                out["final"]["loss_contrasts"][key][s] = {
                    k: stats.summarize(
                        (data[a]["intact_d1"][k].mean() - data[a][s][k].mean())
                        - (data[b]["intact_d1"][k].mean() - data[b][s][k].mean()),
                        (rep[(a, "intact_d1", k)] - rep[(a, s, k)])
                        - (rep[(b, "intact_d1", k)] - rep[(b, s, k)]))
                    for k in ("win", "margin")}

    # ── second opponent profile ──
    folder = RES / "eval_champion"
    if folder.exists():
        champ, hashes, unfinished = read_eval(folder, "champion", lo, n, partial=True)
        out["champion_profile"] = {"unfinished_games": unfinished, "input_sha256": hashes,
                                   "cells": {}}
        for g in champ:
            for s, cell in champ[g].items():
                out["champion_profile"]["cells"].setdefault(g, {})[s] = {
                    k: {**stats.summarize(cell[k].mean(),
                                          stats.arm_mean_samples(cell[k], dw, draws[g])),
                        "per_seed": [float(v) for v in cell[k].mean(1)]}
                    for k in ("win", "margin")}

    # ── learning curves ──
    folder = RES / "eval_curve"
    if folder.exists():
        lo2, n2 = 20265000, 50
        dw2 = stats.cluster_weights(rng, n2, stats.REPLICATES)
        pattern = re.compile(r"(new_\w+?)_s(\d)_step(\d{8})__ava__(\w+)\.json")
        files = defaultdict(dict)
        for path in sorted(folder.glob("*.json")):
            m = pattern.fullmatch(path.name)
            if m:
                files[(m.group(1), int(m.group(3)), m.group(4))][int(m.group(2))] = path
        curves = defaultdict(lambda: defaultdict(list))
        crep = {}
        for (g, step, setting), by_seed in sorted(files.items()):
            if len(by_seed) != 5:
                continue
            win = np.zeros((5, n2))
            margin = np.zeros((5, n2))
            for seed, path in by_seed.items():
                for r in json.loads(path.read_text())["rows"]:
                    win[seed, r["deck_seed"] - lo2] += (UNFIN if r["win"] is None else r["win"]) / 6
                    margin[seed, r["deck_seed"] - lo2] += r["vp_margin"] / 6
            r1 = stats.arm_mean_samples(win, dw2, draws[g])
            crep[(g, step, setting)] = r1
            curves[g][setting].append({
                "step": step, "win": {**stats.summarize(win.mean(), r1),
                                      "per_seed": [float(v) for v in win.mean(1)]},
                "margin": stats.summarize(margin.mean(),
                                          stats.arm_mean_samples(margin, dw2, draws[g]))})
        loss = defaultdict(list)
        for g in curves:
            for a, b in zip(curves[g].get("intact_d1", []), curves[g].get("nonselector_d1", [])):
                assert a["step"] == b["step"]
                loss[g].append({"step": a["step"], **stats.summarize(
                    a["win"]["estimate"] - b["win"]["estimate"],
                    crep[(g, a["step"], "intact_d1")] - crep[(g, a["step"], "nonselector_d1")])})
        out["curves"] = {g: dict(v) for g, v in curves.items()}
        out["curve_loss_other_phase"] = dict(loss)

    # ── training statistics from the logs ──
    out["training"] = {}
    for g in NEW:
        cond = g[4:]
        per_seed = []
        for seed in range(5):
            path = RES / "train" / f"{cond}_s{seed}" / "training_log.csv"
            if not (path.parent / "DONE").exists():
                continue
            rows = list(csv.DictReader(open(path)))
            last = rows[-30:]
            tot = {k: sum(float(r[k]) for r in last) for k in
                   ("stored_role_selection", "stored_own_phase", "stored_other_phase",
                    "replaced_own_phase", "replaced_other_phase")}
            games_last = float(last[-1]["games_total"]) - float(rows[-31]["games_total"])
            stored = tot["stored_role_selection"] + tot["stored_own_phase"] + tot["stored_other_phase"]
            within = tot["stored_own_phase"] + tot["stored_other_phase"]
            per_seed.append({
                "games_total": float(rows[-1]["games_total"]),
                "stored_per_game": stored / games_last,
                "replaced_per_game": (tot["replaced_own_phase"] + tot["replaced_other_phase"]) / games_last,
                "rounds_per_game": float(np.mean([float(r["mean_rounds"]) for r in last])),
                "share_role_selection": tot["stored_role_selection"] / stored,
                "share_own_phase": tot["stored_own_phase"] / stored,
                "share_other_phase": tot["stored_other_phase"] / stored,
                "other_share_within_phases": tot["stored_other_phase"] / within if within else None,
                "elapsed_h": float(rows[-1]["elapsed_s"]) / 3600})
        if per_seed:
            out["training"][g] = {
                "runs": len(per_seed),
                "mean": {k: (float(np.mean([p[k] for p in per_seed]))
                             if per_seed[0][k] is not None else None) for k in per_seed[0]},
                "per_seed": per_seed}

    dest = Path(__file__).resolve().parent
    name = f"training_unfinished_{'upper' if UNFIN else 'lower'}.json"
    (dest / name).write_text(json.dumps(out, indent=1) + "\n")
    for g, cells in out["final"]["cells"].items():
        print(g, {s: round(c["win"]["estimate"], 3) for s, c in cells.items()})
    for k, v in out["final"]["contrasts"].items():
        if "intact_d1" in v:
            w = v["intact_d1"]["win"]
            print(k, round(w["estimate"], 3), [round(x, 3) for x in w["ci95"]])


if __name__ == "__main__":
    main()
