#!/usr/bin/env python3
"""Record the role that each policy selects, greedily, in every bank state
(PROTOCOL.md A5). One policy call per state, no rollouts.

A policy is {label, checkpoint}; checkpoint "ava" is the greedy AVA. Writes
{label: [role per state]} and merges with an existing output file, so that
groups recorded later (RS learners) leave earlier picks unchanged.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rc_common as C  # noqa: E402
import common  # noqa: E402

import torch  # noqa: E402

import xi_measure as X  # noqa: E402

_BANK: list = []


def _picks(policy: dict):
    torch.set_num_threads(1)
    if policy["checkpoint"] == "ava":
        from agents.action_value_agent import ActionValueAgent
        agent = ActionValueAgent(seed=0).eval()
    else:
        agent = C.load_ppo(policy["checkpoint"])
    picks = []
    for rec in _BANK:
        env = rec["snapshot"]
        who = env.unwrapped.agent_name_mapping[env.agent_selection]
        assert who == rec["selector"]
        action = X._proxy_action(env, agent)
        assert action in rec["available_roles"], (policy["label"], rec["state"], action)
        picks.append(int(action))
    return policy["label"], picks


def main():
    global _BANK
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--policies", required=True, help="JSON list of {label, checkpoint}")
    ap.add_argument("--out", required=True, help="choices JSON file")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    with open(Path(args.bank) / "bank.pkl", "rb") as f:
        _BANK = pickle.load(f)
    policies = json.loads(Path(args.policies).read_text())
    out = Path(args.out)
    result = json.loads(out.read_text()) if out.exists() else {}
    todo = [p for p in policies if p["label"] not in result]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for label, picks in pool.imap_unordered(_picks, todo):
            result[label] = picks
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, sort_keys=True) + "\n")
    tmp.replace(out)
    hashes = {p["label"]: (common.sha256_file(C.ROOT / p["checkpoint"])
                           if p["checkpoint"] != "ava" else "ava") for p in policies}
    side = out.with_name(out.stem + "_checkpoints.json")
    old = json.loads(side.read_text()) if side.exists() else {}
    old.update(hashes)
    side.write_text(json.dumps(old, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"recorded": len(todo), "total": len(result)}))


if __name__ == "__main__":
    os.chdir(C.ROOT)
    main()
