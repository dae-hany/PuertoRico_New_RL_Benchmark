"""
collect_bc_dataset.py — behavior-cloning demonstrations from the heuristic
ActionValueAgent (WS1: BC → BC+PPO).

AVA plays ALL THREE seats in eval mode (greedy, ε off), so every decision is
an expert demonstration; each is stored from the acting seat's egocentric
observation. Games are seeded (reset(seed=base+g)) for reproducibility.

Usage (one shard):
  python collect_bc_dataset.py --n_games 1250 --seed 0 \
      --out results/bc_dataset/shard_0.npz

Output .npz (compressed):
  obs float16 (N,293) · action int16 (N,) · mask uint8 (N,200)
  game_id int32 (N,) · seat int8 (N,)
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.action_value_agent import ActionValueAgent


def collect(n_games: int, seed: int, out_path: str, env_mode: str = "standard",
            curriculum_stage: int = 0) -> dict:
    from configs.curriculum import get_stage_config
    game_config = get_stage_config(curriculum_stage)
    if env_mode == "aoe_ablation":
        from env.aoe_ablation_env import AOEAblationEnv
        base = AOEAblationEnv(num_players=3, random_seed_mode=True,
                              game_config=game_config)
    else:
        base = PuertoRicoEnv(num_players=3, random_seed_mode=True,
                             game_config=game_config)
    env = CleanRLAECWrapper(base)

    expert = ActionValueAgent(seed=seed)
    expert.eval()

    obs_l, act_l, mask_l, gid_l, seat_l = [], [], [], [], []
    wins_by_seat = [0.0, 0.0, 0.0]
    t0 = time.time()

    for g in range(n_games):
        env.reset(seed=seed * 1_000_000 + g)
        while env.agents:
            ag = env.agent_selection
            if env.terminations.get(ag, False) or env.truncations.get(ag, False):
                env.step(None)
                continue
            obs = env.observe(ag)
            flat = obs["observation"].astype(np.float16)
            mask = obs["action_mask"].astype(np.uint8)
            seat = env.unwrapped.agent_name_mapping[ag]

            expert.set_env(env.unwrapped)
            obs_t = torch.zeros((1, 1))  # AVA reads the env, not the obs
            mask_t = torch.FloatTensor(obs["action_mask"].astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                a_t, _, _, _ = expert.get_action_and_value(obs_t, mask_t)
            a = int(a_t.item())

            obs_l.append(flat)
            act_l.append(a)
            mask_l.append(mask)
            gid_l.append(g)
            seat_l.append(seat)
            env.step(a)

        scores = env.unwrapped.game.get_scores()
        best = max((s[0], s[1]) for s in scores)
        winners = [i for i, s in enumerate(scores) if (s[0], s[1]) == best]
        for w in winners:
            wins_by_seat[w] += 1.0

        if (g + 1) % max(1, n_games // 10) == 0:
            print(f"  {g+1}/{n_games} games | {len(act_l)} pairs | "
                  f"{time.time()-t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        obs=np.asarray(obs_l, dtype=np.float16),
        action=np.asarray(act_l, dtype=np.int16),
        mask=np.asarray(mask_l, dtype=np.uint8),
        game_id=np.asarray(gid_l, dtype=np.int32),
        seat=np.asarray(seat_l, dtype=np.int8),
    )
    meta = {
        "n_games": n_games, "seed": seed, "pairs": len(act_l),
        "env_mode": env_mode, "curriculum_stage": curriculum_stage,
        "expert": "ActionValueAgent(eval, eps off)",
        "egocentric_obs": True,
        "wins_by_seat": wins_by_seat,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out_path.replace(".npz", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {out_path}: {len(act_l)} pairs ({meta['elapsed_s']}s)")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Collect AVA demonstrations for BC")
    p.add_argument("--n_games", type=int, default=1250)
    p.add_argument("--seed", type=int, default=0, help="shard seed / game-seed base")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--env_mode", type=str, default="standard",
                   choices=["standard", "aoe_ablation"])
    p.add_argument("--curriculum_stage", type=int, default=0, choices=[0, 1, 2, 3])
    args = p.parse_args()
    os.chdir(ROOT)
    collect(args.n_games, args.seed, args.out, args.env_mode, args.curriculum_stage)
