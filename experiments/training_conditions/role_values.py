#!/usr/bin/env python3
"""E4: value of every legal role for its selector under the standard and the
selector-only phase (PROTOCOL.md section 4). One JSON line per state and
reference policy with the final scores of every continuation rollout.

With --choices, records instead which role each evaluated policy selects in
every saved state (one policy call per state, no rollouts).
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

import numpy as np
import torch

import phase_lib as L
import xi_measure as X

_BANK = []
_K = 48
_SEED0 = 0


def _init():
    torch.set_num_threads(1)


def _work(i: int) -> dict:
    rec = _BANK[i]
    seed = _SEED0 + rec["state"]
    started = time.perf_counter()
    roles = {}
    for role in rec["available_roles"]:
        roles[str(role)] = {
            b: L.branch_outcomes(rec["snapshot"], role, rec["selector"], b, seed, _K)["scores"]
            for b in ("S", "A")}
    return {"state": rec["state"], "game": rec["game"], "selector": rec["selector"],
            "recorded_role": rec["role"], "seed": seed, "roles": roles,
            "elapsed_s": round(time.perf_counter() - started, 2)}


def choices(bank, policies, out: Path):
    from agents.action_value_agent import ActionValueAgent
    from agents.ppo_agent import PPOAgent
    result = {}
    for p in policies:
        if p["checkpoint"] == "ava":
            agent = ActionValueAgent(seed=0).eval()
        else:
            state = torch.load(ROOT / p["checkpoint"], map_location="cpu",
                               weights_only=False)["model_state"]
            agent = PPOAgent(obs_dim=293, action_dim=200)
            agent.load_state_dict(state)
            agent.eval()
        picks = []
        for rec in bank:
            env = rec["snapshot"]
            who = env.unwrapped.agent_name_mapping[env.agent_selection]
            assert who == rec["selector"]
            action = X._proxy_action(env, agent)
            assert action in rec["available_roles"], (p["label"], rec["state"], action)
            picks.append(int(action))
        result[p["label"]] = picks
    out.write_text(json.dumps(result) + "\n")


def main():
    global _BANK, _K, _SEED0
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=str(common.RES / "bank"))
    ap.add_argument("--out", default=str(common.RES / "role_values"))
    ap.add_argument("--references", default="ppo_std_s0,ppo_std_s1,ppo_std_s2,ppo_std_s3,ppo_std_s4")
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--seed0", type=int, default=20264000)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--choices", default="", help="JSON list of {label, checkpoint}")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(Path(args.bank) / "bank.pkl", "rb") as f:
        _BANK = pickle.load(f)
    if args.limit:
        _BANK = _BANK[:args.limit]
    if args.choices:
        torch.set_num_threads(2)
        choices(_BANK, json.loads(Path(args.choices).read_text()), out / "choices.json")
        return
    _K, _SEED0 = args.K, args.seed0
    manifest = {"args": vars(args), "head": common.git_head(),
                "protocol_sha256": common.sha256_file(ROOT / "docs" / "original" / "PROTOCOL.ko.md"),
                "source_sha256": common.source_hashes(),
                "bank_sha256": common.sha256_file(Path(args.bank) / "bank.pkl"),
                "states": len(_BANK)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name in args.references.split(","):
        path = out / f"{name}.jsonl"
        if path.exists():
            print(f"skip {name}", flush=True)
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
