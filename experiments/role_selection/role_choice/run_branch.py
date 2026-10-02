#!/usr/bin/env python3
"""Play every legal role of every bank state in the requested versions of its
phase and store the final scores of every continuation rollout
(PROTOCOL.md A2). Same JSON-lines format as E4 (role_values.py), plus the
post-phase state digest of every version.

Tasks are (reference, state) pairs, so the pool does not idle between
references. An interrupted run resumes from its partial files.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rc_common as C  # noqa: E402
import common  # noqa: E402

import torch  # noqa: E402

import phase_lib as L  # noqa: E402
import xi_measure as X  # noqa: E402

_BANK: list = []
_ARGS = None


def _init():
    torch.set_num_threads(1)


_SHARED: dict = {}


def _prebuild(refs):
    """Build each reference policy once in the parent. Forked workers then read
    the same weight pages, which keeps them in the shared CPU cache; a copy per
    worker made the rollouts memory-bound (2026-10-01). The computation is
    unchanged (check C1)."""
    for ref in refs:
        tok = L.reference_token(ref)
        X.set_rollout_policy(tok, None)
        _SHARED[tok] = X._build_policy(tok, 0)


def _use(ref):
    tok = L.reference_token(ref)
    X.set_rollout_policy(tok, None)        # clears the per-process agent cache
    X._AGENT_CACHE[tok] = _SHARED[tok]


def _work(task):
    ref, i = task
    rec = _BANK[i]
    _use(ref)
    seed = _ARGS.seed0 + rec["state"]
    started = time.perf_counter()
    roles, digests, nonsel = {}, {}, {}
    for role in rec["available_roles"]:
        roles[str(role)], digests[str(role)], nonsel[str(role)] = {}, {}, {}
        for b in _ARGS.branches:
            res = L.branch_outcomes(rec["snapshot"], role, rec["selector"], b, seed, _ARGS.K)
            roles[str(role)][b] = res["scores"]
            digests[str(role)][b] = res["post_phase_digest"]
            nonsel[str(role)][b] = res["nonselector_decisions"]
    return {"reference": ref, "state": rec["state"], "game": rec["game"],
            "selector": rec["selector"], "recorded_role": rec["role"], "seed": seed,
            "roles": roles, "digests": digests, "nonselector_decisions": nonsel,
            "elapsed_s": round(time.perf_counter() - started, 2)}


def _parse_states(text: str, n: int) -> list[int]:
    if not text:
        return list(range(n))
    lo, hi = (int(x) for x in text.split("-"))
    return list(range(lo, hi + 1))


def main():
    global _BANK, _ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True, help="folder with bank.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--references", default=",".join(C.REFS))
    ap.add_argument("--branches", default="S,A,D1")
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--seed0", type=int, required=True)
    ap.add_argument("--states", default="", help="inclusive range lo-hi (default: all)")
    ap.add_argument("--workers", type=int, default=64)
    _ARGS = args = ap.parse_args()
    args.branches = args.branches.split(",")
    assert all(b in L.BRANCHES for b in args.branches)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(Path(args.bank) / "bank.pkl", "rb") as f:
        _BANK = pickle.load(f)
    states = _parse_states(args.states, len(_BANK))
    refs = args.references.split(",")
    C.write_manifest(out, args, states=len(states),
                     bank_sha256=common.sha256_file(Path(args.bank) / "bank.pkl"),
                     torch=torch.__version__)

    done = {r: set() for r in refs}
    for r in refs:
        final = out / f"{r}.jsonl"
        if final.exists():
            done[r] = set(states)
            continue
        part = out / f"{r}.partial"
        if part.exists():
            # keep complete lines only; an interrupted write leaves a broken last line
            good = []
            for line in open(part):
                try:
                    done[r].add(json.loads(line)["state"])
                    good.append(line)
                except json.JSONDecodeError:
                    break
            part.write_text("".join(good))
    tasks = [(r, i) for r in refs for i in states if i not in done[r]]
    print(json.dumps({"tasks": len(tasks), "workers": args.workers}), flush=True)
    handles = {r: open(out / f"{r}.partial", "a") for r in refs
               if not (out / f"{r}.jsonl").exists()}
    started = time.time()
    _prebuild(refs)
    with mp.get_context("fork").Pool(args.workers, initializer=_init) as pool:
        for n, row in enumerate(pool.imap_unordered(_work, tasks, chunksize=1), 1):
            h = handles[row["reference"]]
            h.write(json.dumps(row, separators=(",", ":")) + "\n")
            h.flush()
            if n % 50 == 0:
                print(f"{n}/{len(tasks)} tasks, {time.time() - started:.0f}s", flush=True)
    for r, h in handles.items():
        h.close()
        part = out / f"{r}.partial"
        rows = {}
        for line in open(part):
            row = json.loads(line)
            rows[row["state"]] = line
        if sorted(rows) == states:
            with open(out / f"{r}.jsonl", "w") as f:
                for i in states:
                    f.write(rows[i])
            part.unlink()
    if all((out / f"{r}.jsonl").exists() for r in refs):
        (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


if __name__ == "__main__":
    os.chdir(C.ROOT)
    main()
