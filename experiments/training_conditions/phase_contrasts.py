#!/usr/bin/env python3
"""E2: phase branches S, A, D1, D0 from saved states under several reference
policies (PROTOCOL.md section 3). One JSON line per state and reference, with
the final (VP, tie-breaker) of every player in every continuation rollout.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path

import common
from common import HERE, ROOT

import torch

import phase_lib as L
import xi_measure as X

_BANK = []
_K = 48
_SEED0 = 0
_BRANCHES = L.BRANCHES


def _init():
    torch.set_num_threads(1)


def _work(i: int) -> dict:
    rec = _BANK[i]
    seed = _SEED0 + rec["state"]
    started = time.perf_counter()
    row = {"state": rec["state"], "game": rec["game"], "profile": rec["profile"],
           "round": rec["round"], "tercile": rec["tercile"],
           "selector": rec["selector"], "role": rec["role"], "seed": seed,
           "branches": {}}
    for branch in _BRANCHES:
        row["branches"][branch] = L.branch_outcomes(
            rec["snapshot"], rec["role"], rec["selector"], branch, seed, _K)
    row["elapsed_s"] = round(time.perf_counter() - started, 2)
    return row


def main():
    global _BANK, _K, _SEED0, _BRANCHES
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=str(common.RES / "bank"))
    ap.add_argument("--out", default=str(common.RES / "contrasts"))
    ap.add_argument("--references", default="ava_eps,ppo_std_s0,ppo_std_s1,ppo_std_s2,ppo_std_s3,ppo_std_s4")
    ap.add_argument("--branches", default=",".join(L.BRANCHES))
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--seed0", type=int, default=20264000)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--limit", type=int, default=0, help="first n states only (pilot)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(Path(args.bank) / "bank.pkl", "rb") as f:
        _BANK = pickle.load(f)
    if args.limit:
        _BANK = _BANK[:args.limit]
    _K, _SEED0 = args.K, args.seed0
    _BRANCHES = tuple(args.branches.split(","))
    manifest = {"args": vars(args), "head": common.git_head(),
                "protocol_sha256": common.sha256_file(ROOT / "docs" / "original" / "PROTOCOL.ko.md"),
                "source_sha256": common.source_hashes(),
                "bank_sha256": common.sha256_file(Path(args.bank) / "bank.pkl"),
                "states": len(_BANK), "torch": torch.__version__}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for name in args.references.split(","):
        path = out / f"{name}.jsonl"
        if path.exists():
            print(f"skip {name}: {path} exists", flush=True)
            continue
        X.set_rollout_policy(L.reference_token(name), None)
        started = time.time()
        tmp = path.with_suffix(".partial")
        with mp.get_context("fork").Pool(args.workers, initializer=_init) as pool, \
                open(tmp, "w") as f:
            for n, row in enumerate(pool.imap_unordered(_work, range(len(_BANK))), 1):
                row["reference"] = name
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                if n % 50 == 0:
                    print(f"{name}: {n}/{len(_BANK)} states, "
                          f"{time.time() - started:.0f}s", flush=True)
        tmp.replace(path)
        print(f"{name}: done in {time.time() - started:.0f}s", flush=True)
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
