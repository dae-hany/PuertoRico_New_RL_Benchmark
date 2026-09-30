#!/usr/bin/env python3
"""PPO self-play under five training conditions (revision-2 follow-up, E3).

  standard             standard rules, every exposed decision is the policy's
  selector_only        selector-only rules (AOEAblationEnv), as archived
  nonselector_default  standard rules; decisions in phases selected by another
                       player are replaced by the default action
  ownphase_default     standard rules; decisions in phases the player selected
                       itself are replaced by the default action
  random_phase         standard rules; for each player and phase, all of that
                       player's decisions are replaced with probability 2/3

Replaced decisions are executed in the environment but are not stored and do
not count toward the transition budget. The network, optimizer, GAE and PPO
update are imported from the archived train_ppo.py without modification.
With condition standard or selector_only this collector consumes random
numbers in the same order as train_ppo.collect_rollout_one_env.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter, deque

import common  # noqa: F401  (sets thread environment and sys.path)
from common import ROOT, default_preserving, keyed_uniform, occupancy

import numpy as np
import torch
import torch.optim as optim

import train_ppo as T
from agents.ppo_agent import PPOAgent
from configs.constants import Phase

CONDITIONS = ("standard", "selector_only", "nonselector_default",
              "ownphase_default", "random_phase")


def collect(env, agent, num_steps, device, condition, key, state):
    """Collect num_steps stored transitions from one environment.

    state carries the environment's episode counter and the last occupancy
    record across calls, because a call can stop in the middle of a game.
    """
    trained = list(env.possible_agents)
    traj = {p: {"obs": [], "act": [], "logp": [], "val": [],
                "rew": [], "done": [], "mask": []} for p in trained}
    ep_wins, ep_vps, ep_lens, ep_rounds = [], [], [], []
    counts = Counter()
    ep_steps = 0

    def log_episode():
        # player_0's outcome of the game that just ended
        nonlocal ep_steps
        game = env.unwrapped.game
        scores = game.get_scores()
        best = max((s[0], s[1]) for s in scores)
        ep_wins.append(1.0 if (scores[0][0], scores[0][1]) == best else 0.0)
        ep_vps.append(scores[0][0])
        ep_lens.append(ep_steps)
        ep_rounds.append(game.round_number)
        ep_steps = 0

    env.reset()
    state["episode"] += 1
    state["previous"] = None
    stored = 0

    while stored < num_steps:
        name = env.agent_selection
        if env.terminations.get(name, False) or env.truncations.get(name, False):
            for p, t in traj.items():
                if t["done"] and t["done"][-1] == 0.0:
                    t["rew"][-1] = float(env.unwrapped.rewards.get(p, 0.0))
                    t["done"][-1] = 1.0
            if name == "player_0":
                log_episode()
            env.step(None)
            if not env.agents:
                env.reset()
                state["episode"] += 1
                state["previous"] = None
            continue

        game = env.unwrapped.game
        who = env.unwrapped.agent_name_mapping[name]
        phase = game.current_phase
        obs = env.observe(name)
        flat = obs["observation"].astype(np.float32)
        mask = obs["action_mask"].astype(np.float32)

        if phase == Phase.END_ROUND:
            state["previous"] = occupancy(game)
            kind = "role_selection"
            replace = False
        else:
            selector = game.active_role_player_idx()
            kind = "own_phase" if selector == who else "other_phase"
            if condition == "nonselector_default":
                replace = selector != who
            elif condition == "ownphase_default":
                replace = selector == who
            elif condition == "random_phase":
                replace = keyed_uniform(
                    "r2c-train", key, state["episode"], game.round_number,
                    game.active_role.name, who) < 2.0 / 3.0
            else:
                replace = False

        if replace:
            action = default_preserving(mask, game, who, state["previous"])
            env.step(action)
            ep_steps += 1
            counts["replaced_" + kind] += 1
            continue

        obs_t = torch.FloatTensor(flat).unsqueeze(0).to(device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)
        with torch.no_grad():
            action, logp, _, value = agent.get_action_and_value(obs_t, mask_t)
        a = int(action.item())
        env.step(a)
        ep_steps += 1
        counts["stored_" + kind] += 1

        t = traj[name]
        t["obs"].append(flat)
        t["act"].append(a)
        t["logp"].append(float(logp.item()))
        t["val"].append(float(value.item()))
        t["rew"].append(float(env.unwrapped.rewards.get(name, 0.0)))
        t["done"].append(float(env.terminations.get(name, False)
                               or env.truncations.get(name, False)))
        t["mask"].append(mask)
        stored += 1

    # The loop can stop right after the action that ends the game. The dead
    # steps of that game then never run, so patch the other players' terminal
    # rewards and log the game here (fix of 2026-09-30, after the runs; see
    # CHANGES.md).
    if any(env.terminations.values()) or any(env.truncations.values()):
        for p, t in traj.items():
            if t["done"] and t["done"][-1] == 0.0:
                t["rew"][-1] = float(env.unwrapped.rewards.get(p, 0.0))
                t["done"][-1] = 1.0
        log_episode()

    boots = {p: 0.0 for p in trained}
    for p in trained:
        t = traj[p]
        if not t["done"] or t["done"][-1] == 1.0:
            continue
        if (p in env.agents and not env.terminations.get(p, False)
                and not env.truncations.get(p, False)):
            obs_p = env.observe(p)
            obs_t = torch.FloatTensor(obs_p["observation"]).unsqueeze(0).to(device)
            with torch.no_grad():
                boots[p] = float(agent.get_value(obs_t).item())
    return traj, boots, ep_wins, ep_vps, ep_lens, ep_rounds, counts


def train(args):
    torch.set_num_threads(args.threads)
    device = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)
    done_flag = os.path.join(args.out_dir, "DONE")
    if os.path.exists(done_flag):
        raise FileExistsError(f"{args.out_dir} already holds a finished run")

    with open(os.path.join(args.out_dir, "run.json"), "w") as f:
        json.dump({"args": vars(args), "head": common.git_head(),
                   "protocol_sha256": common.sha256_file(common.HERE / "PROTOCOL.md"),
                   "source_sha256": common.source_hashes(),
                   "torch": torch.__version__, "numpy": np.__version__,
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

    log_path = os.path.join(args.out_dir, "training_log.csv")
    fields = ["step", "pg_loss", "v_loss", "ent_loss", "lr", "games_total",
              "win_rate_rolling", "mean_vp_rolling", "mean_ep_len",
              "mean_rounds", "stored_role_selection", "stored_own_phase",
              "stored_other_phase", "replaced_own_phase",
              "replaced_other_phase", "elapsed_s"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    env_mode = "aoe_ablation" if args.condition == "selector_only" else "standard"
    agent = PPOAgent(obs_dim=T.OBS_DIM, action_dim=T.ACT_DIM).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    total_updates = args.total_timesteps // (args.n_steps * args.num_envs)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lambda u: max(0.0, 1.0 - u / max(1, total_updates)))

    envs = [T.make_env(obs_mode="full", env_mode=env_mode,
                       auto_seed_base=args.seed * 1_000_000 + i * 100_000,
                       curriculum_stage=0)
            for i in range(args.num_envs)]
    states = [{"episode": 0, "previous": None} for _ in envs]

    step = 0
    games_total = 0
    next_ckpt = args.ckpt_interval
    wins, vps, lens, rounds = (deque(maxlen=500) for _ in range(4))
    t0 = time.time()

    while step < args.total_timesteps:
        agent.eval()
        obs_b, act_b, logp_b, mask_b, adv_b, ret_b = [], [], [], [], [], []
        counts = Counter()
        for i, env in enumerate(envs):
            traj, boots, ew, evp, el, er, c = collect(
                env, agent, args.n_steps, device, args.condition,
                f"{args.seed}:{i}", states[i])
            wins.extend(ew); vps.extend(evp); lens.extend(el); rounds.extend(er)
            games_total += len(ew)
            counts.update(c)
            for p, t in traj.items():
                if not t["obs"]:
                    continue
                adv, ret = T.compute_gae(
                    np.asarray(t["rew"], dtype=np.float32),
                    np.asarray(t["val"], dtype=np.float32),
                    np.asarray(t["done"], dtype=np.float32),
                    boots[p], args.gamma, args.gae_lambda)
                obs_b.append(np.asarray(t["obs"], dtype=np.float32))
                act_b.append(np.asarray(t["act"], dtype=np.int64))
                logp_b.append(np.asarray(t["logp"], dtype=np.float32))
                mask_b.append(np.asarray(t["mask"], dtype=np.float32))
                adv_b.append(adv)
                ret_b.append(ret)

        step += args.n_steps * args.num_envs
        agent.train()
        pg, vl, ent = T.ppo_update(
            agent, optimizer, np.concatenate(obs_b), np.concatenate(act_b),
            np.concatenate(logp_b), np.concatenate(adv_b), np.concatenate(ret_b),
            np.concatenate(mask_b), args.clip_coef, args.ent_coef, args.vf_coef,
            args.n_epochs, args.batch_size, device, args.max_grad_norm)
        scheduler.step()

        row = [step, round(pg, 5), round(vl, 5), round(ent, 5),
               round(optimizer.param_groups[0]["lr"], 7), games_total,
               round(float(np.mean(wins)), 4) if wins else 0.0,
               round(float(np.mean(vps)), 2) if vps else 0.0,
               round(float(np.mean(lens)), 1) if lens else 0.0,
               round(float(np.mean(rounds)), 2) if rounds else 0.0,
               counts["stored_role_selection"], counts["stored_own_phase"],
               counts["stored_other_phase"], counts["replaced_own_phase"],
               counts["replaced_other_phase"], round(time.time() - t0, 1)]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        if (step // (args.n_steps * args.num_envs)) % 10 == 0:
            print(f"step={step:>9,} games={games_total} "
                  f"sps={step / (time.time() - t0):.0f}", flush=True)

        if step >= next_ckpt:
            path = os.path.join(args.out_dir, "checkpoints", f"ckpt_{step:08d}.pt")
            torch.save({"step": step, "model_state": agent.state_dict(),
                        "args": vars(args)}, path)
            next_ckpt += args.ckpt_interval

    final = os.path.join(args.out_dir, "checkpoints", "ckpt_final.pt")
    torch.save({"step": step, "model_state": agent.state_dict(),
                "args": vars(args)}, final)
    with open(done_flag, "w") as f:
        json.dump({"step": step, "games_total": games_total,
                   "elapsed_s": round(time.time() - t0, 1),
                   "final_sha256": common.sha256_file(final)}, f)
    print(f"done: {final} ({(time.time() - t0) / 3600:.2f} h)", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--total_timesteps", type=int, default=5_000_000)
    p.add_argument("--n_steps", type=int, default=2048)
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_coef", type=float, default=0.2)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--ckpt_interval", type=int, default=500_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    os.chdir(ROOT)
    train(parse_args())
