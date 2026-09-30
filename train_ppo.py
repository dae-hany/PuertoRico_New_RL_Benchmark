"""
train_ppo.py — PPO Self-Play Training for Puerto Rico (paper hyperparameters)

All 3 agents share a single PPOAgent network (parameter-sharing self-play).
Experiences from num_envs independent environments are pooled into one rollout
buffer (n_steps * num_envs total steps) before each PPO update.

Key hyperparameter defaults match the paper specification:
  gamma=1.0  (undiscounted — sparse terminal reward)
  n_steps=2048, n_epochs=10, lr=3e-4, num_envs=8

Usage:
  python train_ppo.py                              # full run
  python train_ppo.py --total_timesteps 10000 \\   # smoke test
    --num_envs 2 --n_steps 256 \\
    --eval_interval 5000 --eval_episodes 10 \\
    --out_dir results/smoke_test

Outputs (in --out_dir):
  training_log.csv   — one row per PPO update
  eval_log.csv       — one row per evaluation checkpoint
  checkpoints/       — ckpt_XXXXXXXX.pt every --ckpt_interval steps
"""

import argparse
import csv
import os
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.ppo_agent import PPOAgent
from agents.heuristic_bots import RandomBot
from configs.constants import Role

OBS_DIM   = 293
ACT_DIM   = 200
N_PLAYERS = 3


# ── environment factory ────────────────────────────────────────────────────────

def make_env(obs_mode: str = 'full', env_mode: str = 'standard',
             auto_seed_base: int | None = None, curriculum_stage: int = 0):
    from configs.curriculum import get_stage_config
    game_config = get_stage_config(curriculum_stage)
    if env_mode == 'aoe_ablation':
        from env.aoe_ablation_env import AOEAblationEnv
        env = AOEAblationEnv(num_players=N_PLAYERS, random_seed_mode=True,
                             auto_seed_base=auto_seed_base,
                             game_config=game_config)
    else:
        env = PuertoRicoEnv(num_players=N_PLAYERS, random_seed_mode=True,
                            auto_seed_base=auto_seed_base,
                            game_config=game_config)
    return CleanRLAECWrapper(env, obs_mode=obs_mode)


# ── single-env rollout collection ─────────────────────────────────────────────

class LeaguePool:
    """
    PSRO-lite opponent population with PFSP sampling (E5, addendum A5).

    Two opponents are drawn per episode with weights ∝ (1 − p_win)² + ε, where
    p_win is the learner's smoothed win rate against that pool member — the
    learner spends most of its experience on opponents it does not yet beat.
    Uniform sampling is recovered by --pfsp_off.
    """

    def __init__(self, specs: list[str], device: str, seed: int = 0,
                 pfsp: bool = True, mode: str = "var"):
        self.specs = specs
        self.pfsp = pfsp
        self.mode = mode
        self.agents = [self._build(s, device) for s in specs]
        self.wins = np.zeros(len(specs))
        self.games = np.zeros(len(specs))
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _build(spec: str, device: str):
        if spec == "random":
            return RandomBot()
        if spec == "ava":
            from agents.action_value_agent import ActionValueAgent
            a = ActionValueAgent(seed=0)
            a.eval()
            return a
        if spec.startswith("ppo:"):
            a = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
            a.load_state_dict(torch.load(spec[4:], map_location=device)["model_state"])
            a.eval()
            for p in a.parameters():
                p.requires_grad_(False)
            return a
        raise ValueError(f"Unknown pool spec '{spec}' (random | ava | ppo:<path>)")

    def weights(self) -> np.ndarray:
        """
        mode='hard' — AlphaStar f_hard = (1-p)^2: prioritises opponents we
            lose to. PATHOLOGICAL here: the champion is unbeatable from
            scratch in 1-vs-2, so p≈0 pins ~87% of episodes on a matchup that
            returns a constant -1 and therefore carries no gradient (measured
            on league gen1: strong vs AVA, 0.000 vs the champion pair).
        mode='var'  — AlphaStar f_var = p(1-p): peaks on EVENLY matched
            opponents, so experience goes where the outcome is still in doubt.
            Default for this project (A7 deviation, 2026-08-08).
        """
        if not self.pfsp:
            return np.ones(len(self.specs)) / len(self.specs)
        p = (self.wins + 1.0) / (self.games + 3.0)   # smoothed win rate
        w = ((1.0 - p) ** 2 if self.mode == "hard" else p * (1.0 - p)) + 0.05
        return w / w.sum()

    def sample(self):
        idx = self.rng.choice(len(self.specs), size=2, p=self.weights())
        return [self.agents[i] for i in idx], idx

    def record(self, idx, won: float) -> None:
        for i in idx:
            self.games[i] += 1
            self.wins[i] += won

    def summary(self) -> str:
        return " ".join(f"{s.split('/')[-1]}:{self.wins[i]:.0f}/{self.games[i]:.0f}"
                        for i, s in enumerate(self.specs))


def collect_rollout_one_env(env, agent, num_steps: int, device: str,
                             training_mode: str = 'self_play',
                             opponent_agents=None, league: "LeaguePool|None" = None):
    """
    Collect num_steps stored transitions from one environment using the shared
    policy, kept in per-player trajectory buffers.

    Per-player buffers are what make GAE valid here: each player's advantages
    bootstrap from that player's own next decision point (not the next actor's),
    each player's episode tail carries its own terminal reward and done flag,
    and no value estimate leaks across players or episodes.

    The env only exposes a player's terminal reward on the dead step that
    follows game end (the game-ending actor is the sole player whose reward
    arrives on a real step), so the dead-step branch patches the terminal
    reward and done flag onto that player's last stored transition.

    training_mode='self_play'   — all seats use the shared policy; num_steps
                                  transitions stored across all seats
    training_mode='fixed_random'— only player_0 trained/stored; opponents use
                                  RandomBot (exactly num_steps player_0 steps)
    """
    trained = list(env.possible_agents) if training_mode == 'self_play' else ["player_0"]
    traj = {p: {"obs": [], "act": [], "logp": [], "val": [],
                "rew": [], "done": [], "mask": []} for p in trained}

    ep_wins   = []
    ep_vps    = []
    ep_lens   = []
    ep_step_count = 0

    league_idx = None
    if league is not None:                          # league: resampled per episode
        fixed_opponents, league_idx = league.sample()
        fixed_opponents = list(fixed_opponents)
    elif opponent_agents is not None:
        fixed_opponents = opponent_agents           # fixed_ckpt: frozen PPO x2
    elif training_mode == 'fixed_random':
        fixed_opponents = [RandomBot(), RandomBot()]
    else:
        fixed_opponents = None

    def log_episode():
        # player_0's outcome of the game that just ended
        nonlocal ep_step_count
        base   = env.unwrapped
        scores = base.game.get_scores()
        best_vp = max(s[0] for s in scores)
        best_tb = max(s[1] for s in scores if s[0] == best_vp)
        winners = [i for i, s in enumerate(scores)
                   if s[0] == best_vp and s[1] == best_tb]
        ep_wins.append(1.0 if 0 in winners else 0.0)
        ep_vps.append(scores[0][0])
        ep_lens.append(ep_step_count)
        ep_step_count = 0
        if league is not None and league_idx is not None:
            league.record(league_idx, ep_wins[-1])

    env.reset()
    stored = 0

    while stored < num_steps:
        agent_name = env.agent_selection
        term  = env.terminations.get(agent_name, False)
        trunc = env.truncations.get(agent_name, False)

        if term or trunc:
            # Game over. PettingZoo's _was_dead_step clears the rewards dict,
            # so only the FIRST dead step still sees every player's terminal
            # reward — patch all trained players' last transitions in one
            # pass here. Later dead steps of the same episode find done=1 and
            # skip; the game-ending actor's own transition already carries its
            # reward from the real step (replacing it is idempotent).
            for p, t in traj.items():
                if t["done"] and t["done"][-1] == 0.0:
                    t["rew"][-1]  = float(env.unwrapped.rewards.get(p, 0.0))
                    t["done"][-1] = 1.0
            if agent_name == "player_0":
                log_episode()
            env.step(None)
            if not env.agents:
                env.reset()
                if league is not None:              # fresh opponents each episode
                    sampled, league_idx = league.sample()
                    fixed_opponents[:] = list(sampled)
            continue

        obs  = env.observe(agent_name)
        flat = obs["observation"].astype(np.float32)
        mask = obs["action_mask"].astype(np.float32)

        obs_t  = torch.FloatTensor(flat).unsqueeze(0).to(device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)

        if training_mode in ('fixed_random', 'fixed_ckpt', 'league'):
            p_idx = int(agent_name.split('_')[1])
            if p_idx != 0:
                opp = fixed_opponents[p_idx - 1]
                if hasattr(opp, "set_env"):     # AVA needs the live engine
                    opp.set_env(env.unwrapped)
                with torch.no_grad():
                    if isinstance(opp, PPOAgent):
                        # frozen checkpoint opponents act greedily (their
                        # evaluated identity — see PREREG addendum A5)
                        action_t, _, _, _ = opp.get_action_and_value(
                            obs_t, mask_t, deterministic=True)
                    else:
                        action_t, _, _, _ = opp.get_action_and_value(obs_t, mask_t)
                env.step(int(action_t.item()))
                ep_step_count += 1
                continue

        with torch.no_grad():
            action, logp, _, value = agent.get_action_and_value(obs_t, mask_t)

        a = int(action.item())
        env.step(a)
        ep_step_count += 1

        rew  = float(env.unwrapped.rewards.get(agent_name, 0.0))
        done = float(env.terminations.get(agent_name, False) or
                     env.truncations.get(agent_name, False))

        t = traj[agent_name]
        t["obs"].append(flat)
        t["act"].append(a)
        t["logp"].append(float(logp.item()))
        t["val"].append(float(value.item()))
        t["rew"].append(rew)
        t["done"].append(done)
        t["mask"].append(mask)
        stored += 1

    # The loop can stop right after the action that ends the game. The dead
    # steps of that game then never run, so patch the other players' terminal
    # rewards and log the game here (fix of 2026-09-30, see CHANGES.md).
    if any(env.terminations.values()) or any(env.truncations.values()):
        for p, t in traj.items():
            if t["done"] and t["done"][-1] == 0.0:
                t["rew"][-1]  = float(env.unwrapped.rewards.get(p, 0.0))
                t["done"][-1] = 1.0
        log_episode()

    # Truncation bootstrap per player: value of the current state from that
    # player's own (egocentric) view. Only needed when the player's trailing
    # transitions belong to an episode still in progress; GAE zeroes the
    # bootstrap term whenever the tail is terminal.
    bootstrap_vals = {p: 0.0 for p in trained}
    for p in trained:
        t = traj[p]
        if not t["done"] or t["done"][-1] == 1.0:
            continue
        if (p in env.agents and
                not env.terminations.get(p, False) and
                not env.truncations.get(p, False)):
            obs_p = env.observe(p)
            obs_t = torch.FloatTensor(obs_p["observation"]).unsqueeze(0).to(device)
            with torch.no_grad():
                bootstrap_vals[p] = float(agent.get_value(obs_t).item())

    return traj, bootstrap_vals, ep_wins, ep_vps, ep_lens


# ── GAE ───────────────────────────────────────────────────────────────────────

def compute_gae(rew_buf, val_buf, done_buf, bootstrap_val, gamma, gae_lambda):
    """
    GAE over a single player's trajectory. done_buf[t] marks that step t's own
    action ended the episode, so step t bootstraps from nothing and the
    accumulator resets — the following index belongs to the next episode.
    """
    n        = len(rew_buf)
    adv_buf  = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    next_val = bootstrap_val

    for t in reversed(range(n)):
        nonterminal = 1.0 - done_buf[t]
        delta      = rew_buf[t] + gamma * next_val * nonterminal - val_buf[t]
        last_gae   = delta + gamma * gae_lambda * nonterminal * last_gae
        adv_buf[t] = last_gae
        next_val   = val_buf[t]

    ret_buf = adv_buf + val_buf
    return adv_buf, ret_buf


# ── PPO update ────────────────────────────────────────────────────────────────

def ppo_update(agent, optimizer, obs_buf, act_buf, logp_buf, adv_buf, ret_buf,
               mask_buf, clip_coef, ent_coef, vf_coef, n_epochs, batch_size,
               device, max_grad_norm):
    n = len(obs_buf)
    obs_t    = torch.FloatTensor(obs_buf).to(device)
    act_t    = torch.LongTensor(act_buf).to(device)
    logp_old = torch.FloatTensor(logp_buf).to(device)
    adv_t    = torch.FloatTensor(adv_buf).to(device)
    ret_t    = torch.FloatTensor(ret_buf).to(device)
    mask_t   = torch.FloatTensor(mask_buf).to(device)

    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    pg_losses, v_losses, ent_losses = [], [], []

    for _ in range(n_epochs):
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            _, new_logp, entropy, new_val = agent.get_action_and_value(
                obs_t[b], mask_t[b], action=act_t[b]
            )
            new_val = new_val.squeeze(-1)

            logratio = new_logp - logp_old[b]
            ratio    = logratio.exp()
            adv_b    = adv_t[b]

            pg1 = -adv_b * ratio
            pg2 = -adv_b * ratio.clamp(1 - clip_coef, 1 + clip_coef)
            pg_loss  = torch.max(pg1, pg2).mean()
            v_loss   = 0.5 * (new_val - ret_t[b]).pow(2).mean()
            ent_loss = entropy.mean()
            loss     = pg_loss + vf_coef * v_loss - ent_coef * ent_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()

            pg_losses.append(pg_loss.item())
            v_losses.append(v_loss.item())
            ent_losses.append(ent_loss.item())

    return float(np.mean(pg_losses)), float(np.mean(v_losses)), float(np.mean(ent_losses))


# ── in-training evaluation (PPO vs Random × 2) ────────────────────────────────

def run_eval(agent, n_episodes: int, device: str, obs_mode: str = 'full',
             env_mode: str = 'standard', greedy: bool = True,
             curriculum_stage: int = 0) -> dict:
    """Run n_episodes of PPO (player_0) vs 2 RandomBots. Returns stats dict.

    greedy=True evaluates the deterministic (argmax) policy, matching the
    offline evaluation protocol.
    """
    random_agents = [RandomBot(), RandomBot()]
    wins, vps, ep_lens = [], [], []

    for _ in range(n_episodes):
        env = make_env(obs_mode=obs_mode, env_mode=env_mode,
                       curriculum_stage=curriculum_stage)
        env.reset()
        ep_step = 0

        while env.agents:
            agent_name = env.agent_selection
            term  = env.terminations.get(agent_name, False)
            trunc = env.truncations.get(agent_name, False)
            if term or trunc:
                env.step(None)
                continue

            obs  = env.observe(agent_name)
            flat = obs["observation"].astype(np.float32)
            mask = obs["action_mask"].astype(np.float32)
            obs_t  = torch.FloatTensor(flat).unsqueeze(0).to(device)
            mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)

            p_idx = env.unwrapped.agent_name_mapping[agent_name]
            if p_idx == 0:
                with torch.no_grad():
                    action_t, _, _, _ = agent.get_action_and_value(
                        obs_t, mask_t, deterministic=greedy)
                action = int(action_t.item())
            else:
                action_t, _, _, _ = random_agents[p_idx - 1].get_action_and_value(obs_t, mask_t)
                action = int(action_t.item())

            env.step(action)
            ep_step += 1

        base   = env.unwrapped
        scores = base.game.get_scores()
        best_vp = max(s[0] for s in scores)
        best_tb = max(s[1] for s in scores if s[0] == best_vp)
        winners = [i for i, s in enumerate(scores)
                   if s[0] == best_vp and s[1] == best_tb]
        wins.append(1.0 if 0 in winners else 0.0)
        vps.append(scores[0][0])
        ep_lens.append(ep_step)

    return {
        "win_rate":    float(np.mean(wins)),
        "mean_vp":     float(np.mean(vps)),
        "std_vp":      float(np.std(vps)),
        "mean_ep_len": float(np.mean(ep_lens)),
    }


# ── main training loop ────────────────────────────────────────────────────────

def train(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    train_csv = os.path.join(args.out_dir, "training_log.csv")
    eval_csv  = os.path.join(args.out_dir, "eval_log.csv")

    with open(train_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "step", "pg_loss", "v_loss", "ent_loss", "lr",
            "episodes", "win_rate_rolling", "mean_vp_rolling", "mean_ep_len",
        ])
    with open(eval_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "step", "win_rate", "mean_vp", "std_vp", "mean_ep_len",
        ])

    # Optional WandB
    use_wandb = args.use_wandb
    if use_wandb:
        import wandb
        wandb.init(project="puerto_rico_ppo", config=vars(args))

    # Agent + optimizer
    agent     = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device)
        agent.load_state_dict(ckpt["model_state"])
        print(f"Warm-started from {args.init_from}")
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    # league: PSRO-lite population sampled per episode (E5)
    league_pool = None
    if args.training_mode == 'league':
        if not args.opponent_pool:
            raise ValueError("--opponent_pool is required for training_mode=league")
        league_pool = LeaguePool([s.strip() for s in args.opponent_pool.split(',')],
                                 device, seed=args.seed, pfsp=not args.pfsp_off,
                                 mode=args.pfsp_mode)
        print(f"League pool ({'uniform' if args.pfsp_off else 'PFSP-' + args.pfsp_mode}): "
              f"{league_pool.specs}")

    # fixed_ckpt: frozen PPO opponents in seats 1-2 (E5 best-response runs)
    opponent_agents = None
    if args.training_mode == 'fixed_ckpt':
        if not args.opponent_ckpt:
            raise ValueError("--opponent_ckpt is required for training_mode=fixed_ckpt")
        opp = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
        opp_ckpt = torch.load(args.opponent_ckpt, map_location=device)
        opp.load_state_dict(opp_ckpt["model_state"])
        opp.eval()
        for prm in opp.parameters():
            prm.requires_grad_(False)
        opponent_agents = [opp, opp]
        print(f"Frozen opponents (x2, greedy) from {args.opponent_ckpt}")

    # LR: linear decay to 0 over total_timesteps
    total_updates = args.total_timesteps // (args.n_steps * args.num_envs)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lambda u: max(0.0, 1.0 - u / max(1, total_updates))
    )

    # Build envs once; reuse across rollouts. Each env draws its episode seeds
    # from a disjoint range derived from --seed, so runs are reproducible while
    # every episode still gets a fresh deal and governor draw.
    envs = [make_env(obs_mode=args.obs_mode, env_mode=args.env_mode,
                     auto_seed_base=args.seed * 1_000_000 + i * 100_000,
                     curriculum_stage=args.curriculum_stage)
            for i in range(args.num_envs)]

    global_step      = 0
    update_count     = 0
    next_ckpt_step   = args.ckpt_interval
    next_eval_step   = args.eval_interval

    recent_wins  = deque(maxlen=500)
    recent_vps   = deque(maxlen=500)
    recent_lens  = deque(maxlen=500)

    t0 = time.time()
    print(f"Training PPO | total_timesteps={args.total_timesteps:,} | "
          f"num_envs={args.num_envs} | n_steps={args.n_steps} | "
          f"gamma={args.gamma} | lr={args.lr}")

    while global_step < args.total_timesteps:
        agent.eval()

        # Collect n_steps from each env; GAE runs per (env, player) trajectory
        # so advantages never mix players or leak across episode boundaries.
        all_obs, all_act, all_logp, all_mask = [], [], [], []
        adv_parts, ret_parts                 = [], []

        for env in envs:
            traj, boots, ew, evp, el = collect_rollout_one_env(
                env, agent, args.n_steps, device, training_mode=args.training_mode,
                opponent_agents=opponent_agents, league=league_pool)
            recent_wins.extend(ew)
            recent_vps.extend(evp)
            recent_lens.extend(el)

            for p, t in traj.items():
                if not t["obs"]:
                    continue
                adv, ret = compute_gae(
                    np.asarray(t["rew"],  dtype=np.float32),
                    np.asarray(t["val"],  dtype=np.float32),
                    np.asarray(t["done"], dtype=np.float32),
                    boots[p], args.gamma, args.gae_lambda,
                )
                all_obs.append(np.asarray(t["obs"],  dtype=np.float32))
                all_act.append(np.asarray(t["act"],  dtype=np.int64))
                all_logp.append(np.asarray(t["logp"], dtype=np.float32))
                all_mask.append(np.asarray(t["mask"], dtype=np.float32))
                adv_parts.append(adv)
                ret_parts.append(ret)

        steps_this_update = args.n_steps * args.num_envs
        global_step      += steps_this_update
        update_count     += 1

        obs_buf  = np.concatenate(all_obs)
        act_buf  = np.concatenate(all_act)
        logp_buf = np.concatenate(all_logp)
        mask_buf = np.concatenate(all_mask)
        adv_buf  = np.concatenate(adv_parts)
        ret_buf  = np.concatenate(ret_parts)

        agent.train()
        pg_l, v_l, ent_l = ppo_update(
            agent, optimizer, obs_buf, act_buf, logp_buf, adv_buf, ret_buf,
            mask_buf, args.clip_coef, args.ent_coef, args.vf_coef,
            args.n_epochs, args.batch_size, device, args.max_grad_norm,
        )
        scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]
        wr     = float(np.mean(recent_wins))  if recent_wins  else 0.0
        mvp    = float(np.mean(recent_vps))   if recent_vps   else 0.0
        mlen   = float(np.mean(recent_lens))  if recent_lens  else 0.0
        sps    = global_step / (time.time() - t0)

        with open(train_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                global_step, round(pg_l, 5), round(v_l, 5), round(ent_l, 5),
                round(cur_lr, 7), len(recent_wins),
                round(wr, 4), round(mvp, 2), round(mlen, 1),
            ])

        if use_wandb:
            import wandb
            wandb.log({"step": global_step, "pg_loss": pg_l, "v_loss": v_l,
                       "ent_loss": ent_l, "lr": cur_lr,
                       "win_rate_rolling": wr, "mean_vp_rolling": mvp}, step=global_step)

        print(f"step={global_step:>9,} | wr={wr:.3f} | vp={mvp:.1f} | "
              f"pg={pg_l:.4f} v={v_l:.4f} | sps={sps:.0f}")

        # Evaluation checkpoint
        if global_step >= next_eval_step:
            agent.eval()
            print(f"  [eval] running {args.eval_episodes} games…", flush=True)
            t_eval = time.time()
            stats = run_eval(agent, args.eval_episodes, device, obs_mode=args.obs_mode,
                             env_mode=args.env_mode,
                             curriculum_stage=args.curriculum_stage)
            elapsed_eval = time.time() - t_eval
            with open(eval_csv, "a", newline="") as f:
                csv.writer(f).writerow([
                    global_step,
                    round(stats["win_rate"],    4),
                    round(stats["mean_vp"],     2),
                    round(stats["std_vp"],      2),
                    round(stats["mean_ep_len"], 1),
                ])
            print(f"  [eval] step={global_step:,} | "
                  f"win_rate={stats['win_rate']:.3f} | "
                  f"mean_vp={stats['mean_vp']:.1f} | "
                  f"ep_len={stats['mean_ep_len']:.0f} | "
                  f"elapsed={elapsed_eval:.0f}s")
            if use_wandb:
                import wandb
                wandb.log({"eval/win_rate": stats["win_rate"],
                           "eval/mean_vp": stats["mean_vp"],
                           "eval/mean_ep_len": stats["mean_ep_len"]}, step=global_step)
            next_eval_step += args.eval_interval

        # Training checkpoint
        if global_step >= next_ckpt_step:
            ckpt_path = os.path.join(ckpt_dir, f"ckpt_{global_step:08d}.pt")
            torch.save({
                "step":        global_step,
                "model_state": agent.state_dict(),
                "opt_state":   optimizer.state_dict(),
                "args":        vars(args),
            }, ckpt_path)
            print(f"  [ckpt] saved → {ckpt_path}")
            next_ckpt_step += args.ckpt_interval

    # Final checkpoint
    final_path = os.path.join(ckpt_dir, "ckpt_final.pt")
    torch.save({
        "step":        global_step,
        "model_state": agent.state_dict(),
        "args":        vars(args),
    }, final_path)
    print(f"\nTraining done. Final checkpoint → {final_path}")
    print(f"Total time: {(time.time()-t0)/3600:.2f} h")

    if use_wandb:
        import wandb
        wandb.finish()


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="PPO Self-Play Training — Puerto Rico (paper defaults)")
    p.add_argument("--total_timesteps", type=int,   default=5_000_000)
    p.add_argument("--n_steps",         type=int,   default=2048,
                   help="Rollout steps per env per update")
    p.add_argument("--batch_size",      type=int,   default=512)
    p.add_argument("--n_epochs",        type=int,   default=10)
    p.add_argument("--gamma",           type=float, default=1.0,
                   help="Discount factor (1.0 = undiscounted, as in paper)")
    p.add_argument("--gae_lambda",      type=float, default=0.95)
    p.add_argument("--clip_coef",       type=float, default=0.2)
    p.add_argument("--ent_coef",        type=float, default=0.01)
    p.add_argument("--vf_coef",         type=float, default=0.5)
    p.add_argument("--lr",              type=float, default=3e-4)
    p.add_argument("--max_grad_norm",   type=float, default=0.5)
    p.add_argument("--num_envs",        type=int,   default=8,
                   help="Number of independent environments for rollout pooling")
    p.add_argument("--seed",            type=int,   default=42)
    p.add_argument("--eval_interval",   type=int,   default=50_000,
                   help="Run evaluation every N timesteps")
    p.add_argument("--eval_episodes",   type=int,   default=500,
                   help="Number of evaluation games (PPO vs 2 Random); 500 keeps "
                        "the eval SE (~0.022) well below the contrasts of interest")
    p.add_argument("--ckpt_interval",   type=int,   default=500_000)
    p.add_argument("--out_dir",         type=str,   default="results/ppo_v2")
    p.add_argument("--device",          type=str,   default="auto")
    p.add_argument("--use_wandb",       action="store_true", default=False)
    p.add_argument("--obs_mode",        type=str, default="full",
                   choices=["full", "self_only"],
                   help="Observation mode: full (all players visible) or "
                        "self_only (opponent dims zeroed, for RQ3-C2 ablation)")
    p.add_argument("--training_mode",   type=str, default="self_play",
                   choices=["self_play", "fixed_random", "fixed_ckpt", "league"],
                   help="self_play: shared policy for all agents (standard self-play); "
                        "fixed_random: only player_0 trained, opponents are fixed RandomBot")
    p.add_argument("--env_mode",        type=str, default="standard",
                   choices=["standard", "aoe_ablation"],
                   help="standard: original Puerto Rico; "
                        "aoe_ablation: selector-only phases (AOE ablated)")
    p.add_argument("--curriculum_stage", type=int, default=0,
                   choices=[0, 1, 2, 3],
                   help="WS2 curriculum ladder: 0/3 = full game, "
                        "1 = production-only + 3 goods, 2 = + violet buildings "
                        "(configs/curriculum.py); crossed with --env_mode for "
                        "the Curriculum x AOE factorial")
    p.add_argument("--opponent_pool",   type=str, default="",
                   help="league mode: comma list of pool specs "
                        "(random | ava | ppo:<ckpt path>)")
    p.add_argument("--pfsp_mode",       type=str, default="var",
                   choices=["var", "hard"],
                   help="league weighting: var = p(1-p) (evenly matched, "
                        "default) | hard = (1-p)^2 (loses-to, wastes budget "
                        "on unwinnable opponents here)")
    p.add_argument("--pfsp_off",        action="store_true",
                   help="league mode: uniform opponent sampling instead of PFSP")
    p.add_argument("--opponent_ckpt",   type=str, default="",
                   help="PPO checkpoint for the two frozen greedy opponents "
                        "(required with --training_mode fixed_ckpt; E5 BR runs)")
    p.add_argument("--init_from",       type=str, default="",
                   help="checkpoint to warm-start the agent from "
                        "(e.g., a bc_train.py checkpoint for BC+PPO)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.chdir(ROOT)
    train(args)
