#!/usr/bin/env python3
"""E1: reanalysis of the archived learning curves (PROTOCOL.md section 2).

Reads the archived game logs of ten checkpoints per run, five runs per training
arm, each evaluated against two greedy AVA opponents on decks 0-49 with all six
seat permutations. No game is played here.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import common
from common import HERE, ROOT

import numpy as np

import stats

ARMS = {"standard": "std", "selector_only": "abl"}
BASE = ROOT / "results" / "rerun_20260804"


def load(arm_key: str):
    runs, steps_ref, inputs = [], None, {}
    for seed in range(5):
        folder = BASE / f"{ARMS[arm_key]}_sp_full_s{seed}" / "retro_vs_ava"
        steps = sorted(p.name for p in folder.glob("step_*"))
        if steps_ref is None:
            steps_ref = steps
        assert steps == steps_ref, (arm_key, seed)
        per_step = []
        for step in steps:
            files = sorted(glob.glob(str(folder / step / "games_*.jsonl")))
            assert len(files) == 1, (folder, step, files)
            inputs[str(Path(files[0]).relative_to(ROOT))] = common.sha256_file(files[0])
            win = np.zeros((50, 6))
            margin = np.zeros((50, 6))
            length = np.zeros((50, 6))
            seen = np.zeros((50, 6), dtype=bool)
            for line in open(files[0]):
                row = json.loads(line)
                if row["type"] != "game":
                    continue
                deck, perm = row["env_seed"], row["perm"]
                focal_seat = row["seating"].index(0)
                vp = row["total_vp_seat"]
                others = [vp[i] for i in range(3) if i != focal_seat]
                win[deck, perm] = float(0 in row["winners_agent"])
                margin[deck, perm] = vp[focal_seat] - sum(others) / 2
                length[deck, perm] = row["ep_steps"]
                assert not seen[deck, perm]
                seen[deck, perm] = True
            assert seen.all(), (folder, step)
            per_step.append({"win": win.mean(1), "margin": margin.mean(1),
                             "length": length.mean(1)})
        runs.append(per_step)
    steps_int = [int(s.split("_")[1]) for s in steps_ref]
    return runs, steps_int, inputs


def main():
    rng = np.random.default_rng(stats.RNG_SEED)
    deck_w = stats.cluster_weights(rng, 50, stats.REPLICATES)
    data, inputs, steps = {}, {}, None
    for arm in ARMS:
        runs, steps, files = load(arm)
        inputs.update(files)
        data[arm] = runs
    draws = {arm: stats.seed_indices(rng, 5, stats.REPLICATES) for arm in ARMS}
    out = {"steps": steps, "arms": {}, "difference_standard_minus_selector_only": {},
           "replicates": stats.REPLICATES, "rng_seed": stats.RNG_SEED,
           "units": "training seeds resampled within arm; 50 decks resampled jointly",
           "input_sha256": inputs}
    samples = {}
    for arm in ARMS:
        out["arms"][arm] = {}
        for metric in ("win", "margin", "length"):
            rows = []
            for k in range(len(steps)):
                values = np.stack([data[arm][s][k][metric] for s in range(5)])
                rep = stats.arm_mean_samples(values, deck_w, draws[arm])
                samples[(arm, metric, k)] = rep
                rows.append({"step": steps[k], **stats.summarize(values.mean(), rep),
                             "per_seed": [float(v) for v in values.mean(1)]})
            out["arms"][arm][metric] = rows
    for metric in ("win", "margin"):
        rows = []
        for k in range(len(steps)):
            point = (out["arms"]["standard"][metric][k]["estimate"]
                     - out["arms"]["selector_only"][metric][k]["estimate"])
            rep = samples[("standard", metric, k)] - samples[("selector_only", metric, k)]
            rows.append({"step": steps[k], **stats.summarize(point, rep)})
        out["difference_standard_minus_selector_only"][metric] = rows
    # change in the gap between the first and the last checkpoint
    for metric in ("win", "margin"):
        first = samples[("standard", metric, 0)] - samples[("selector_only", metric, 0)]
        last = samples[("standard", metric, len(steps) - 1)] - samples[("selector_only", metric, len(steps) - 1)]
        d = out["difference_standard_minus_selector_only"][metric]
        out["difference_standard_minus_selector_only"][metric + "_last_minus_first"] = \
            stats.summarize(d[-1]["estimate"] - d[0]["estimate"], last - first)
    dest = common.RES / "analysis"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "archived_curves.json").write_text(json.dumps(out, indent=1) + "\n")
    for arm in ARMS:
        print(arm, " ".join(f"{r['estimate']:.3f}" for r in out["arms"][arm]["win"]))
    print("gap ", " ".join(f"{r['estimate']:.3f}" for r in out["difference_standard_minus_selector_only"]["win"]))
    print("gap lo", " ".join(f"{r['ci95'][0]:.3f}" for r in out["difference_standard_minus_selector_only"]["win"]))
    print("gap hi", " ".join(f"{r['ci95'][1]:.3f}" for r in out["difference_standard_minus_selector_only"]["win"]))
    print(out["difference_standard_minus_selector_only"]["win_last_minus_first"])


if __name__ == "__main__":
    main()
