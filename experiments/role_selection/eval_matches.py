#!/usr/bin/env python3
"""Evaluate focal agents against fixed opponent pairs in the standard game
(PROTOCOL.md B6 and D): every deck in all six seatings, greedy.

    eval_matches.py --focal focal.json --opponents opponents.json \
        --decks 20266000:20266166 --out <dir>

focal.json: list of {label, spec}; opponents.json: {label: [spec, spec]}.
One output file per (focal, opponents) pair.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rc_common as C  # noqa: E402
import common  # noqa: E402

import torch  # noqa: E402

import match_lib as M  # noqa: E402


def task(job):
    torch.set_num_threads(1)
    label, spec, opp_label, opp_specs, decks, dest = job
    started = time.perf_counter()
    focal = M.Agent(spec)
    opponents = [M.Agent(s) for s in opp_specs]
    rows = [M.play(focal, opponents, d, p) for d in decks for p in range(6)]
    value = {"label": label, "spec": spec, "opponents": opp_label,
             "opponent_specs": opp_specs, "rows": rows}
    out = Path(dest)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    tmp.replace(out)
    return out.name, len(rows), round(time.perf_counter() - started, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--focal", required=True)
    ap.add_argument("--opponents", required=True)
    ap.add_argument("--decks", default="20266000:20266166")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.decks.split(":"))
    decks = list(range(lo, hi))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    focal = json.loads(Path(args.focal).read_text())
    opponents = json.loads(Path(args.opponents).read_text())
    files = set()
    for f in focal:
        for key in ("checkpoint", "learner", "inphase"):
            if key in f["spec"]:
                files.add(f["spec"][key])
    for specs in opponents.values():
        for s in specs:
            for key in ("checkpoint", "learner", "inphase"):
                if key in s:
                    files.add(s[key])
    tag = f"{Path(args.focal).stem}__{Path(args.opponents).stem}"
    C.write_manifest(out / f"manifest_{tag}", args, decks=[lo, hi],
                     checkpoints_sha256={p: common.sha256_file(C.ROOT / p) for p in sorted(files)},
                     torch=torch.__version__)
    jobs = []
    for f in focal:
        for opp_label, specs in opponents.items():
            dest = out / f"{f['label']}__{opp_label}.json"
            if not dest.exists():
                jobs.append((f["label"], f["spec"], opp_label, specs, decks, str(dest)))
    print(json.dumps({"tasks": len(jobs), "workers": args.workers}), flush=True)
    for path in sorted(files):          # shared weight pages after fork
        M._ppo(path)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as pool:
        for fut in as_completed([pool.submit(task, j) for j in jobs]):
            print(json.dumps(fut.result()), flush=True)
    (out / f"DONE_{tag}").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


if __name__ == "__main__":
    os.chdir(C.ROOT)
    main()
