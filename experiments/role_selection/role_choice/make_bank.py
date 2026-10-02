#!/usr/bin/env python3
"""Confirmatory state bank (PROTOCOL.md A1).

250 source games with the seatings of phase_bank.seat_agents (even games:
three archived SP-PPO policies, greedy; odd games: three epsilon-AVA). Four
role-selection states are drawn uniformly without replacement from each game.
Pass 1 records the metadata of every candidate, pass 2 replays the games and
saves environment snapshots; the state digests of the two passes must agree.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rc_common as C  # noqa: E402
import common  # noqa: E402

import torch  # noqa: E402

import phase_bank as PB  # noqa: E402
import phase_lib as L  # noqa: E402

_DECK0 = 0


def _meta(g: int):
    torch.set_num_threads(1)
    return g, PB.play(g, _DECK0, keep=None)


def _snap(job):
    torch.set_num_threads(1)
    g, keep = job
    return g, [r for r in PB.play(g, _DECK0, keep=set(keep)) if "snapshot" in r]


def main():
    global _DECK0
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=250)
    ap.add_argument("--deck0", type=int, default=20265000)
    ap.add_argument("--per_game", type=int, default=4)
    ap.add_argument("--sample_seed", type=int, default=20265999)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "bank_confirm"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "bank.pkl").exists():
        raise FileExistsError(out / "bank.pkl")
    _DECK0 = args.deck0

    with mp.get_context("fork").Pool(args.workers) as pool:
        played = dict(pool.map(_meta, range(args.games)))
    rng = random.Random(args.sample_seed)
    chosen = []
    for g in range(args.games):
        recs = played[g]
        if len(recs) < args.per_game:
            raise RuntimeError(f"game {g} has {len(recs)} candidates")
        for i in sorted(rng.sample(range(len(recs)), args.per_game)):
            chosen.append(recs[i])

    cuts = {}
    by_profile = defaultdict(list)
    for r in chosen:
        by_profile[r["profile"]].append(r["round"])
    for profile, rounds in by_profile.items():
        rounds = sorted(rounds)
        cuts[profile] = [rounds[len(rounds) // 3], rounds[2 * len(rounds) // 3]]
    for r in chosen:
        t1, t2 = cuts[r["profile"]]
        r["tercile"] = 0 if r["round"] <= t1 else (1 if r["round"] <= t2 else 2)

    keep = defaultdict(list)
    for r in chosen:
        keep[r["game"]].append(r["candidate"])
    with mp.get_context("fork").Pool(args.workers) as pool:
        snaps = dict(pool.map(_snap, sorted(keep.items())))
    by_key = {(g, rec["candidate"]): rec for g, rows in snaps.items() for rec in rows}

    bank, index = [], []
    for i, r in enumerate(chosen):
        rec = by_key[(r["game"], r["candidate"])]
        assert rec["digest"] == r["digest"], "replay produced a different state"
        assert L.state_digest(rec["snapshot"].unwrapped.game) == r["digest"]
        meta = {k: r[k] for k in ("game", "deck_seed", "profile", "candidate", "round",
                                  "tercile", "selector", "role", "available_roles",
                                  "digest")}
        meta["state"] = i
        index.append(meta)
        bank.append({**meta, "snapshot": rec["snapshot"]})
    with open(out / "bank.pkl", "wb") as f:
        pickle.dump(bank, f, protocol=pickle.HIGHEST_PROTOCOL)
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    C.write_manifest(out, args,
                     candidates=sum(len(v) for v in played.values()),
                     candidates_per_game={str(g): len(v) for g, v in played.items()},
                     states=len(bank), source_games=len(keep), tercile_cuts=cuts,
                     bank_sha256=common.sha256_file(out / "bank.pkl"),
                     checkpoints_sha256={
                         L.archived_checkpoint("std", s):
                         common.sha256_file(C.ROOT / L.archived_checkpoint("std", s))
                         for s in range(5)})
    print(json.dumps({"states": len(bank), "source_games": len(keep), "cuts": cuts}))


if __name__ == "__main__":
    os.chdir(C.ROOT)
    main()
