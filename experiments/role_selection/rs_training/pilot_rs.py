#!/usr/bin/env python3
"""RS pilot (PROTOCOL.md B5).

  pilot_rs.py baseline   uniform role selection + F in-phase against two F,
                         decks 20269000-20269099, focal seat 0, 1, 2 (300 games)
  pilot_rs.py decide     reads the baseline and the 30-minute throughput run
                         (pilot/THROUGHPUT.json) and writes PILOT.json with the
                         opponents and the budget fixed by the B5 rules
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rc_common as C  # noqa: E402

import torch  # noqa: E402

import match_lib as M  # noqa: E402

HERE = Path(__file__).resolve().parent


def _game(job):
    torch.set_num_threads(1)
    deck, seat = job
    perm = next(i for i, s in enumerate(M.SEATINGS) if s.index(0) == seat)
    focal = M.Agent({"kind": "random_roles", "inphase": C.CHAMPION})
    opp = [M.Agent({"kind": "ppo", "checkpoint": C.CHAMPION}) for _ in range(2)]
    return M.play(focal, opp, deck, perm)


def baseline():
    jobs = [(d, s) for d in range(20269000, 20269100) for s in range(3)]
    with mp.get_context("fork").Pool(32) as pool:
        rows = pool.map(_game, jobs)
    wins = [r["win"] for r in rows if r["win"] is not None]
    value = {"games": len(rows), "finished": len(wins), "win_rate": sum(wins) / len(wins),
             "rows": rows}
    (HERE / "pilot").mkdir(exist_ok=True)
    (HERE / "pilot" / "baseline.json").write_text(json.dumps(value) + "\n")
    print(json.dumps({k: value[k] for k in ("games", "finished", "win_rate")}))


def decide():
    base = json.loads((HERE / "pilot" / "baseline.json").read_text())
    thr = json.loads((HERE / "pilot" / "throughput_S_s0" / "THROUGHPUT.json").read_text())
    opponents = "sppo0" if base["win_rate"] >= 0.05 else "ava"
    per_hour = thr["transitions_per_hour"]
    budget = min(1_000_000, int(per_hour * 20 // 50_000) * 50_000)
    budget = max(budget, 200_000)
    value = {"baseline_win_rate": base["win_rate"], "baseline_games": base["finished"],
             "opponents": opponents, "transitions_per_hour": per_hour,
             "throughput_run": thr, "budget": budget,
             "rule": "PROTOCOL.md B5: opponents=ava if baseline < 0.05; "
                     "budget=min(1e6, floor50k(20 h x throughput)), at least 2e5"}
    (HERE / "PILOT.json").write_text(json.dumps(value, indent=1) + "\n")
    print(json.dumps(value))


if __name__ == "__main__":
    os.chdir(C.ROOT)
    {"baseline": baseline, "decide": decide}[sys.argv[1]]()
