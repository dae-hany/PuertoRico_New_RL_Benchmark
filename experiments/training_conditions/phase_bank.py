#!/usr/bin/env python3
"""Collect and save the state bank for E2/E4 (PROTOCOL.md section 3.1).

Pass 1 plays every source game and records the metadata and state digest of
each role-selection state. After stratified sampling, pass 2 replays the games
and saves complete environment snapshots of the sampled states. The digests
of the two passes must agree.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import common
from common import HERE, N_PLAYERS, ROLE_NAMES, ROOT

import torch

import phase_lib as L
import xi_measure as X
from agents.action_value_agent import ActionValueAgent
from agents.ppo_agent import PPOAgent
from configs.constants import Phase

_PPO = {}


def ppo(seed: int):
    if seed not in _PPO:
        path = ROOT / L.archived_checkpoint("std", seed)
        state = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
        agent = PPOAgent(obs_dim=293, action_dim=200)
        agent.load_state_dict(state)
        _PPO[seed] = agent.eval()
    return _PPO[seed]


def seat_agents(g: int, deck_seed: int):
    if g % 2 == 0:
        h = g // 2
        return "ppo", [ppo((h + i) % 5) for i in range(N_PLAYERS)]
    return "ava_eps", [ActionValueAgent(seed=deck_seed * 10 + i) for i in range(N_PLAYERS)]


def play(g: int, deck0: int, keep: set | None):
    """Play source game g. Returns candidate records; snapshots only for the
    candidate indices in `keep` (None = metadata only)."""
    deck_seed = deck0 + g
    env = X._make_env("standard")
    env.reset(seed=deck_seed)
    profile, agents = seat_agents(g, deck_seed)
    records, index, steps = [], 0, 0
    while env.agents:
        X._skip_dead(env)
        if not env.agents:
            break
        who = env.unwrapped.agent_name_mapping[env.agent_selection]
        game = env.unwrapped.game
        action = X._proxy_action(env, agents[who])
        if game.current_phase == Phase.END_ROUND and action in ROLE_NAMES:
            rec = {"game": g, "deck_seed": deck_seed, "profile": profile,
                   "candidate": index, "round": int(game.round_number),
                   "selector": who, "role": int(action),
                   "available_roles": sorted(int(r) for r in game.available_roles),
                   "digest": L.state_digest(game)}
            if keep is not None and index in keep:
                rec["snapshot"] = copy.deepcopy(env)
            records.append(rec)
            index += 1
        env.step(action)
        steps += 1
        if steps >= L.STEP_LIMIT:
            raise RuntimeError(f"source game {g} exceeded the decision limit")
    return records


def sample(candidates, per_cell: int, cap: int, seed: int):
    rng = random.Random(seed)
    by_profile = defaultdict(list)
    for c in candidates:
        by_profile[c["profile"]].append(c)
    cells = defaultdict(list)
    cuts = {}
    for profile, rows in by_profile.items():
        rounds = sorted(r["round"] for r in rows)
        t1, t2 = rounds[len(rounds) // 3], rounds[2 * len(rounds) // 3]
        cuts[profile] = [t1, t2]
        for r in rows:
            tercile = 0 if r["round"] <= t1 else (1 if r["round"] <= t2 else 2)
            r["tercile"] = tercile
            cells[(profile, r["role"], tercile)].append(r)
    for rows in cells.values():
        rng.shuffle(rows)
    used = defaultdict(int)
    picked = defaultdict(list)
    keys = sorted(cells)
    progress = True
    while progress:
        progress = False
        for key in keys:
            if len(picked[key]) >= per_cell:
                continue
            rows = cells[key]
            while rows:
                r = rows.pop()
                if used[r["game"]] < cap:
                    used[r["game"]] += 1
                    picked[key].append(r)
                    progress = True
                    break
    short = {str(k): len(v) for k, v in picked.items() if len(v) < per_cell}
    if short or len(picked) != len(keys):
        raise RuntimeError(f"cells that could not be filled: {short}")
    chosen = [r for key in keys for r in picked[key]]
    return chosen, cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=126)
    ap.add_argument("--deck0", type=int, default=20263000)
    ap.add_argument("--per_cell", type=int, default=14)
    ap.add_argument("--cap", type=int, default=8)
    ap.add_argument("--sample_seed", type=int, default=20263999)
    ap.add_argument("--out", default=str(common.RES / "bank"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "bank.pkl").exists():
        raise FileExistsError(out / "bank.pkl")
    torch.set_num_threads(1)

    candidates = []
    for g in range(args.games):
        candidates.extend(play(g, args.deck0, keep=None))
    chosen, cuts = sample(candidates, args.per_cell, args.cap, args.sample_seed)

    keep = defaultdict(set)
    for r in chosen:
        keep[r["game"]].add(r["candidate"])
    snapshots = {}
    for g in sorted(keep):
        for rec in play(g, args.deck0, keep=keep[g]):
            if "snapshot" in rec:
                snapshots[(g, rec["candidate"])] = rec
    bank, index = [], []
    for i, r in enumerate(chosen):
        rec = snapshots[(r["game"], r["candidate"])]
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
    manifest = {"args": vars(args), "candidates": len(candidates),
                "states": len(bank), "source_games": len(keep),
                "tercile_cuts": cuts, "head": common.git_head(),
                "protocol_sha256": common.sha256_file(ROOT / "docs" / "original" / "PROTOCOL.ko.md"),
                "source_sha256": common.source_hashes(),
                "bank_sha256": common.sha256_file(out / "bank.pkl"),
                "checkpoints_sha256": {
                    L.archived_checkpoint("std", s):
                    common.sha256_file(ROOT / L.archived_checkpoint("std", s))
                    for s in range(5)}}
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("candidates", "states", "source_games",
                                                "tercile_cuts")}))


if __name__ == "__main__":
    import os
    os.chdir(ROOT)
    main()
