#!/usr/bin/env python3
"""Role-selection-only PPO (PROTOCOL.md part B).

The learner acts only at its own role selections. Every other decision, its
own in-phase decisions included, is made by the fixed policy F (SP-PPO-0,
greedy). Conditions:

  S    no replacement
  D    in phases the learner selected, the opponents' decisions are replaced
       by the default action d1
  Rnd  in each phase, whoever selected it, the opponents' decisions are
       replaced by d1 with probability 1/3 (keyed draw)

Batches contain whole games only, so every trajectory ends with its terminal
reward. GAE and the PPO update are imported unchanged from train_ppo.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rc_common as C  # noqa: E402
import common  # noqa: E402
from common import default_preserving, keyed_uniform, occupancy, winners_of  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.optim as optim  # noqa: E402

import train_ppo as T  # noqa: E402
import xi_measure as X  # noqa: E402
from agents.ppo_agent import PPOAgent  # noqa: E402
from configs.constants import Phase  # noqa: E402

CONDITIONS = ("S", "D", "Rnd")


def fixed_agents(kind: str):
    """Policies of the opponents (two) and of the learner's in-phase decisions."""
    inphase = C.load_ppo(C.CHAMPION)
    if kind == "sppo0":
        return inphase, [inphase, inphase]
    from agents.action_value_agent import ActionValueAgent
    return inphase, [ActionValueAgent(seed=0).eval(), ActionValueAgent(seed=0).eval()]


def collect(env, agent, inphase, opponents, num_steps, device, condition, seed, env_i, state):
    """Play whole games until at least num_steps learner transitions are stored."""
    traj = {k: [] for k in ("obs", "act", "logp", "val", "rew", "done", "mask")}
    log = {"win": [], "vp_margin": [], "rounds": []}
    counts = Counter()
    stored = 0
    while True:
        env.reset()
        state["episode"] += 1
        ep = state["episode"]
        seat = int(keyed_uniform("rs-seat", seed, env_i, ep) * 3)
        others = [i for i in range(3) if i != seat]
        opp_of = {others[0]: opponents[0], others[1]: opponents[1]}
        previous = None
        game = env.unwrapped.game
        steps = 0
        while env.agents:
            name = env.agent_selection
            if env.terminations.get(name, False) or env.truncations.get(name, False):
                env.step(None)
                continue
            who = env.unwrapped.agent_name_mapping[name]
            phase = game.current_phase
            obs = env.observe(name)
            mask = obs["action_mask"]
            if phase == Phase.END_ROUND:
                previous = occupancy(game)
            if phase == Phase.END_ROUND and who == seat:
                flat = obs["observation"].astype(np.float32)
                m = mask.astype(np.float32)
                with torch.no_grad():
                    a, logp, _, value = agent.get_action_and_value(
                        torch.from_numpy(flat).unsqueeze(0).to(device),
                        torch.from_numpy(m).unsqueeze(0).to(device))
                action = int(a.item())
                traj["obs"].append(flat)
                traj["act"].append(action)
                traj["logp"].append(float(logp.item()))
                traj["val"].append(float(value.item()))
                traj["rew"].append(0.0)
                traj["done"].append(0.0)
                traj["mask"].append(m)
                stored += 1
                counts["learner_role_selections"] += 1
            elif who == seat:
                action = X._proxy_action(env, inphase)
                counts["learner_inphase"] += 1
            else:
                replace = False
                if phase != Phase.END_ROUND:
                    selector = game.active_role_player_idx()
                    if condition == "D":
                        replace = selector == seat
                    elif condition == "Rnd":
                        replace = keyed_uniform("rs-rnd", seed, env_i, ep, game.round_number,
                                                game.active_role.name) < 1.0 / 3.0
                if replace:
                    action = default_preserving(mask, game, who, previous)
                    counts["replaced_opponent"] += 1
                else:
                    action = X._proxy_action(env, opp_of[who])
                    counts["opponent_policy"] += 1
            env.step(action)
            steps += 1
            if steps >= 20000:
                raise RuntimeError("game exceeded the decision limit")
        scores = game.get_scores()
        # the environment's terminal reward (pr_env._calculate_all_rewards):
        # +1 for a shared or sole first place, -1 otherwise
        reward = 1.0 if seat in winners_of(scores) else -1.0
        if not traj["done"] or traj["done"][-1] == 1.0:
            raise RuntimeError("a game ended without a learner role selection")
        traj["rew"][-1] = reward
        traj["done"][-1] = 1.0
        vp = [s[0] for s in scores]
        log["win"].append(1.0 if seat in winners_of(scores) else 0.0)
        log["vp_margin"].append(vp[seat] - max(vp[i] for i in others))
        log["rounds"].append(game.round_number)
        if stored >= num_steps:
            return traj, log, counts


def train(args):
    torch.set_num_threads(args.threads)
    device = "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        raise FileExistsError(f"{out} already holds a finished run")
    C.write_manifest(out, args, torch=torch.__version__, numpy=np.__version__,
                     champion_sha256=common.sha256_file(C.ROOT / C.CHAMPION),
                     started=time.strftime("%Y-%m-%d %H:%M:%S"))
    fields = ["step", "update", "pg_loss", "v_loss", "ent_loss", "lr", "games_total",
              "win_rate_rolling", "vp_margin_rolling", "rounds_rolling",
              "replaced_opponent", "opponent_policy", "elapsed_s"]
    with open(out / "training_log.csv", "w", newline="") as f:
        csv.writer(f).writerow(fields)

    inphase, opponents = fixed_agents(args.opponents)
    agent = PPOAgent(obs_dim=T.OBS_DIM, action_dim=T.ACT_DIM).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    per_update = args.n_steps * args.num_envs
    total_updates = max(1, args.budget // per_update)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lambda u: max(0.0, 1.0 - u / total_updates))
    envs = [T.make_env(obs_mode="full", env_mode="standard",
                       auto_seed_base=args.seed * 1_000_000 + i * 100_000, curriculum_stage=0)
            for i in range(args.num_envs)]
    states = [{"episode": 0} for _ in envs]
    step, update, games = 0, 0, 0
    interval = max(1, args.budget // 10)
    next_ckpt = interval
    wins, margins, rounds = (deque(maxlen=1000) for _ in range(3))
    t0 = time.time()
    while step < args.budget:
        agent.eval()
        batch = {k: [] for k in ("obs", "act", "logp", "mask", "adv", "ret")}
        counts = Counter()
        for i, env in enumerate(envs):
            traj, log, c = collect(env, agent, inphase, opponents, args.n_steps, device,
                                   args.condition, args.seed, i, states[i])
            counts.update(c)
            wins.extend(log["win"]); margins.extend(log["vp_margin"]); rounds.extend(log["rounds"])
            games += len(log["win"])
            adv, ret = T.compute_gae(np.asarray(traj["rew"], np.float32),
                                     np.asarray(traj["val"], np.float32),
                                     np.asarray(traj["done"], np.float32),
                                     0.0, args.gamma, args.gae_lambda)
            batch["obs"].append(np.asarray(traj["obs"], np.float32))
            batch["act"].append(np.asarray(traj["act"], np.int64))
            batch["logp"].append(np.asarray(traj["logp"], np.float32))
            batch["mask"].append(np.asarray(traj["mask"], np.float32))
            batch["adv"].append(adv)
            batch["ret"].append(ret)
            step += len(traj["act"])
        agent.train()
        pg, vl, ent = T.ppo_update(
            agent, optimizer, np.concatenate(batch["obs"]), np.concatenate(batch["act"]),
            np.concatenate(batch["logp"]), np.concatenate(batch["adv"]),
            np.concatenate(batch["ret"]), np.concatenate(batch["mask"]),
            args.clip_coef, args.ent_coef, args.vf_coef, args.n_epochs, args.batch_size,
            device, args.max_grad_norm)
        scheduler.step()
        update += 1
        row = [step, update, round(pg, 5), round(vl, 5), round(ent, 5),
               round(optimizer.param_groups[0]["lr"], 7), games,
               round(float(np.mean(wins)), 4), round(float(np.mean(margins)), 2),
               round(float(np.mean(rounds)), 2), counts["replaced_opponent"],
               counts["opponent_policy"], round(time.time() - t0, 1)]
        with open(out / "training_log.csv", "a", newline="") as f:
            csv.writer(f).writerow(row)
        if update % 10 == 0:
            print(f"step={step:,} games={games} win={np.mean(wins):.3f} "
                  f"tps={step / (time.time() - t0):.1f}", flush=True)
        while step >= next_ckpt and next_ckpt < args.budget:
            torch.save({"step": step, "model_state": agent.state_dict(), "args": vars(args)},
                       out / "checkpoints" / f"ckpt_{next_ckpt:08d}.pt")
            next_ckpt += interval
        if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
            (out / "THROUGHPUT.json").write_text(json.dumps({
                "transitions": step, "games": games, "elapsed_s": round(time.time() - t0, 1),
                "transitions_per_hour": step / (time.time() - t0) * 3600}, indent=1) + "\n")
            return
    final = out / "checkpoints" / "ckpt_final.pt"
    torch.save({"step": step, "model_state": agent.state_dict(), "args": vars(args)}, final)
    (out / "DONE").write_text(json.dumps({"step": step, "games": games,
                                          "elapsed_s": round(time.time() - t0, 1),
                                          "final_sha256": common.sha256_file(final)}) + "\n")
    print(f"done: {final} ({(time.time() - t0) / 3600:.2f} h)", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--budget", type=int, required=True, help="learner role-selection transitions")
    p.add_argument("--opponents", default="sppo0", choices=["sppo0", "ava"])
    p.add_argument("--n_steps", type=int, default=256)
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
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max_minutes", type=float, default=0.0, help="pilot: stop and report throughput")
    return p.parse_args()


if __name__ == "__main__":
    os.chdir(C.ROOT)
    train(parse_args())
