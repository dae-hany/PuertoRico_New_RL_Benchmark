#!/usr/bin/env python3
"""Fixed-policy evaluation with decision replacement (PROTOCOL.md sections 5.2-5.3).

A focal PPO policy plays the standard game against two fixed opponents under
all six seat permutations of every deck. Modes:

  intact        the policy's own actions
  nonselector   its decisions in phases selected by another player are replaced
  own_phase     its decisions in phases it selected itself are replaced
  random_phase  with probability 2/3 per phase, its decisions in that phase are
                replaced (same keyed draw as the STEP 5 control)

Role selections are never replaced. The default action is d1 (status-preserving
in Mayor) or d0 (archived: pass, otherwise the lowest legal index).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import common
from common import HERE, ROOT, default_lowest, default_preserving, occupancy, winners_of

import numpy as np
import torch

torch.set_num_threads(1)

from agents.action_value_agent import ActionValueAgent
from agents.ppo_agent import PPOAgent
from configs.constants import Phase
from evaluate import SEATINGS, make_env

MODES = ("intact", "nonselector", "own_phase", "random_phase")
ROLES = ("SETTLER", "MAYOR", "BUILDER", "CRAFTSMAN", "TRADER", "CAPTAIN")
CHAMPION = "results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt"
STEP_LIMIT = 20000


def load_policy(path):
    ckpt = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    model = PPOAgent(obs_dim=293, action_dim=200)
    model.load_state_dict(ckpt["model_state"])
    return model.eval()


def phase_randomized(seed, permutation, game) -> bool:
    """Identical to the STEP 5 draw (experiments5/pr_controls.py)."""
    key = (f"r2-pr-20260930:{seed}:{permutation}:{game.round_number}:"
           f"{game.active_role.name}:{game.active_role_player_idx()}")
    value = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return value < (2 * (1 << 64)) // 3


def proposed(env, agent):
    obs = env.observe(env.agent_selection)
    if hasattr(agent, "set_env"):
        agent.set_env(env.unwrapped)
    x = torch.from_numpy(obs["observation"].astype(np.float32)).unsqueeze(0)
    mask = torch.from_numpy(obs["action_mask"].astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        if isinstance(agent, PPOAgent):
            action, *_ = agent.get_action_and_value(x, mask, deterministic=True)
        else:
            action, *_ = agent.get_action_and_value(x, mask)
    return int(action.item()), obs["action_mask"]


def episode(policy, opponents, deck_seed, permutation, mode, default):
    env = make_env()
    env.reset(seed=deck_seed)
    game = env.unwrapped.game
    seating = SEATINGS[permutation]
    agents = [policy, *opponents]
    focal = seating.index(0)
    agents = [agents[i] for i in seating]
    counts = Counter()
    roles = {r: Counter() for r in ROLES}
    previous = None
    steps = 0
    signature = hashlib.sha256()
    while env.agents:
        name = env.agent_selection
        if env.terminations[name] or env.truncations[name]:
            env.step(None)
            continue
        if steps >= STEP_LIMIT:
            break
        who = env.unwrapped.agent_name_mapping[name]
        phase = game.current_phase
        if phase == Phase.END_ROUND:
            previous = occupancy(game)
        selector = game.active_role_player_idx() if phase != Phase.END_ROUND else None
        role = game.active_role.name if phase != Phase.END_ROUND else "ROLE_SELECTION"
        proposal, mask = proposed(env, agents[who])
        action = proposal
        replace = False
        if who == focal and phase != Phase.END_ROUND:
            own = selector == who
            kind = "own" if own else "other"
            counts["calls_" + kind] += 1
            roles[role]["calls_" + kind] += 1
            replace = ((mode == "nonselector" and not own)
                       or (mode == "own_phase" and own)
                       or (mode == "random_phase"
                           and phase_randomized(deck_seed, permutation, game)))
            if replace:
                action = (default_preserving(mask, game, who, previous)
                          if default == "d1" else default_lowest(mask))
                counts["replaced_" + kind] += 1
                roles[role]["replaced_" + kind] += 1
                if action != proposal:
                    counts["changed_" + kind] += 1
                    roles[role]["changed_" + kind] += 1
        elif who == focal:
            counts["role_selections"] += 1
        signature.update(f"{steps},{who},{action};".encode())
        env.step(action)
        steps += 1
    natural = not env.agents
    scores = game.get_scores()
    winners = winners_of(scores)
    metrics = getattr(env.unwrapped, "episode_metrics", None) or {}
    stats = (metrics.get("player_stats") or {}).get(f"player_{focal}")
    return {
        "deck_seed": deck_seed, "permutation": permutation, "focal_seat": focal,
        "natural_terminal": natural,
        "scores": [[int(s[0]), int(s[1])] for s in scores],
        "win": int(focal in winners) if natural else None,
        "win_share": (1 / len(winners) if focal in winners else 0.0) if natural else None,
        "vp_margin": scores[focal][0] - sum(scores[i][0] for i in range(3) if i != focal) / 2,
        "steps": steps, "rounds": game.round_number, "counts": dict(counts),
        "role_counts": {k: dict(v) for k, v in roles.items()},
        "focal_stats": stats, "trace_sha256": signature.hexdigest(),
    }


def task(spec):
    label, path, profile, mode, default, decks, destination = spec
    started = time.perf_counter()
    policy = load_policy(path)
    if profile == "ava":
        opponents = [ActionValueAgent(seed=0).eval(), ActionValueAgent(seed=0).eval()]
    else:
        champion = load_policy(CHAMPION)
        opponents = [champion, champion]
    rows = [episode(policy, opponents, deck, permutation, mode, default)
            for deck in decks for permutation in range(6)]
    value = {"label": label, "checkpoint": path,
             "checkpoint_sha256": common.sha256_file(ROOT / path),
             "profile": profile, "mode": mode, "default": default, "rows": rows}
    out = Path(destination)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    tmp.replace(out)
    return {"file": out.name, "games": len(rows),
            "unfinished": sum(not r["natural_terminal"] for r in rows),
            "elapsed_s": round(time.perf_counter() - started, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", required=True,
                    help="JSON file: list of {label, checkpoint}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--decks", default="20261000:20261128")
    ap.add_argument("--profile", default="ava", choices=["ava", "champion"])
    ap.add_argument("--settings", default="intact:d1,nonselector:d1,own_phase:d1,"
                    "random_phase:d1,nonselector:d0,random_phase:d0")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.decks.split(":"))
    decks = list(range(lo, hi))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policies = json.loads(Path(args.policies).read_text())
    manifest = {"args": vars(args), "head": common.git_head(),
                "protocol_sha256": common.sha256_file(HERE / "PROTOCOL.md"),
                "source_sha256": common.source_hashes(), "decks": [lo, hi],
                "policies": policies, "torch": torch.__version__}
    tag = f"{Path(args.policies).stem}_{args.profile}"
    (out / f"manifest_{tag}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tasks = []
    for p in policies:
        for setting in args.settings.split(","):
            mode, default = setting.split(":")
            assert mode in MODES and default in ("d0", "d1")
            dest = out / f"{p['label']}__{args.profile}__{mode}_{default}.json"
            if not dest.exists():
                tasks.append((p["label"], p["checkpoint"], args.profile, mode,
                              default, decks, str(dest)))
    print(json.dumps({"tasks": len(tasks), "workers": args.workers}), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(task, t) for t in tasks]):
            print(json.dumps(future.result()), flush=True)
    (out / f"DONE_{tag}").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
