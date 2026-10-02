#!/usr/bin/env python3
"""Natural-frequency weights for the E4 bank (PROTOCOL.md A5, descriptive).

Replays the 126 source games of the E4 bank (metadata only, same seeds as
phase_bank.py) and counts the role-selection candidates in each stratum
(profile x recorded role x third of the game, with the bank's own cut points).
Each bank state gets a weight proportional to N_c / 14, the number of
candidates of its stratum over the 14 states drawn from it.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rc_common as C  # noqa: E402

import torch  # noqa: E402

import phase_bank as PB  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "natural_weights_e4.json"


def _meta(g):
    torch.set_num_threads(1)
    return PB.play(g, 20263000, keep=None)


def main():
    manifest = json.loads((C.E4_BANK / "manifest.json").read_text())
    cuts = manifest["tercile_cuts"]
    with mp.get_context("fork").Pool(32) as pool:
        played = pool.map(_meta, range(manifest["args"]["games"]))
    cand = [r for rows in played for r in rows]
    assert len(cand) == manifest["candidates"], (len(cand), manifest["candidates"])
    counts = Counter()
    for r in cand:
        t1, t2 = cuts[r["profile"]]
        t = 0 if r["round"] <= t1 else (1 if r["round"] <= t2 else 2)
        counts[(r["profile"], r["role"], t)] += 1
    index = json.loads((C.E4_BANK / "index.json").read_text())
    per_cell = Counter((r["profile"], r["role"], r["tercile"]) for r in index)
    weights = [counts[(r["profile"], r["role"], r["tercile"])] / per_cell[(r["profile"], r["role"], r["tercile"])]
               for r in index]
    total = sum(weights)
    weights = [w * len(weights) / total for w in weights]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"weights": weights, "candidates": len(cand),
                               "strata": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(counts.items())}},
                              indent=1) + "\n")
    print(json.dumps({"candidates": len(cand), "strata": len(counts)}))


if __name__ == "__main__":
    os.chdir(C.ROOT)
    main()
