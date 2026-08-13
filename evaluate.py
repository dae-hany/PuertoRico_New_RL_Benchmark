"""
evaluate.py — Standalone evaluation for Puerto Rico trained agents.

Usage:
  python evaluate.py \\
      --checkpoint results/ppo_v2/checkpoints/ckpt_final.pt \\
      --agents ppo random random \\
      --n_games 1000

Agent tokens:
  ppo    — PPOAgent loaded from --checkpoint
  random — RandomBot (stateless uniform-random)
  ava    — ActionValueAgent (one-step lookahead heuristic, pure Δ_i⁺ greedy)
  mcts   — MCTSAgent (Max^N UCT planning, uses --mcts_sims / --mcts_depth)

Outputs:
  - Formatted table to stdout
  - JSON result file saved to --out_dir
  - If --log_roles: role distribution JSON saved alongside
"""

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.ppo_agent import PPOAgent
from agents.heuristic_bots import RandomBot
from agents.action_value_agent import ActionValueAgent
from agents.mcts_agent import MCTSAgent
from configs.constants import Phase, Role

OBS_DIM = 293
ACT_DIM = 200


# ── Wilson score 95% confidence interval for a proportion ────────────────────

def wilson_ci(wins: int, n: int, z: float = 1.96):
    """Returns (lower, upper) Wilson score CI for win_rate = wins/n."""
    if n == 0:
        return 0.0, 0.0
    p    = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


# ── environment factory ───────────────────────────────────────────────────────

def make_env(env_mode='standard', egocentric=True, obs_mode='full',
             game_config=None):
    if env_mode == 'aoe_ablation':
        from env.aoe_ablation_env import AOEAblationEnv
        env = AOEAblationEnv(num_players=3, random_seed_mode=True,
                             game_config=game_config)
    else:
        env = PuertoRicoEnv(num_players=3, random_seed_mode=True,
                            game_config=game_config)
    return CleanRLAECWrapper(env, obs_mode=obs_mode, egocentric=egocentric)


# ── MCTS leaf-evaluation variants (E1 diagnosis cells; 'sign' is the baseline) ─

def _leaf_margin(env):
    """Normalized VP-margin leaf: r_i = tanh((vp_i - best other vp) / 10)."""
    scores = env.unwrapped.game.get_scores()
    vps = [s[0] for s in scores]
    r = np.empty(3, dtype=np.float32)
    for i in range(3):
        others = max(vps[j] for j in range(3) if j != i)
        r[i] = math.tanh((vps[i] - others) / 10.0)
    return r


def _make_leaf_avah():
    """Rank-sign over AVA's state heuristic H(s) — scale matches 'sign' leaf."""
    ava = ActionValueAgent(seed=0)
    ava.eval()

    def _leaf(env):
        game = env.unwrapped.game
        h = [ava._compute_heuristic(game, i) for i in range(3)]
        best = max(h)
        winners = [i for i, v in enumerate(h) if v == best]
        share = 1.0 / len(winners)
        r = np.full(3, -1.0, dtype=np.float32)
        for w in winners:
            r[w] = share
        return r

    return _leaf


# ── agent builder ─────────────────────────────────────────────────────────────

def build_agents(tokens: list[str], checkpoint: str, device: str,
                 mcts_sims: int = 200, mcts_depth: int = 100,
                 checkpoint2: str | None = None, seed: int = 0,
                 checkpoint_bc: str | None = None,
                 mcts_dets: int = 1, mcts_leaf: str = "sign") -> list:
    # Depth sentinel: <= 0 means "no cap" (rollouts run to game end). The CLI
    # is int-typed, so None cannot be passed directly — 0 is the sentinel.
    mcts_depth = mcts_depth if (mcts_depth is not None and mcts_depth > 0) else None
    if mcts_leaf == "margin":
        leaf_fn = _leaf_margin
    elif mcts_leaf == "avah":
        leaf_fn = _make_leaf_avah()
    else:
        leaf_fn = None  # baseline 'sign' leaf inside MCTSAgent

    agents = []
    ppo_loaded = None

    for tok in tokens:
        tok = tok.lower()
        if tok == "ppo":
            if ppo_loaded is None:
                if not checkpoint:
                    raise ValueError("--checkpoint is required when using 'ppo' agent token")
                if not os.path.exists(checkpoint):
                    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
                ckpt = torch.load(checkpoint, map_location=device)
                ppo_agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
                ppo_agent.load_state_dict(ckpt["model_state"])
                ppo_agent.eval()
                ppo_loaded = ppo_agent
                print(f"Loaded PPO checkpoint: {checkpoint}  "
                      f"(step={ckpt.get('step', '?')})")
            agents.append(ppo_loaded)
        elif tok == "ppo2":
            if checkpoint2 is None:
                raise ValueError("--checkpoint2 is required when using 'ppo2' agent token")
            if not os.path.exists(checkpoint2):
                raise FileNotFoundError(f"Checkpoint2 not found: {checkpoint2}")
            ckpt2 = torch.load(checkpoint2, map_location=device)
            ppo2 = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
            ppo2.load_state_dict(ckpt2["model_state"])
            ppo2.eval()
            agents.append(ppo2)
            print(f"Loaded PPO2 checkpoint: {checkpoint2}  (step={ckpt2.get('step', '?')})")
        elif tok == "bc":
            if not checkpoint_bc:
                raise ValueError("--checkpoint_bc is required when using 'bc' agent token")
            if not os.path.exists(checkpoint_bc):
                raise FileNotFoundError(f"BC checkpoint not found: {checkpoint_bc}")
            ckpt_bc = torch.load(checkpoint_bc, map_location=device)
            bc = PPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM).to(device)
            bc.load_state_dict(ckpt_bc["model_state"])
            bc.eval()
            agents.append(bc)
            print(f"Loaded BC checkpoint: {checkpoint_bc}  (step={ckpt_bc.get('step', '?')})")
        elif tok == "random":
            agents.append(RandomBot())
        elif tok == "ava":
            agents.append(ActionValueAgent(seed=seed))
        elif tok == "mcts":
            agents.append(MCTSAgent(num_simulations=mcts_sims,
                                    max_rollout_depth=mcts_depth,
                                    seed=seed,
                                    leaf_eval=leaf_fn,
                                    num_determinizations=mcts_dets))
            print(f"MCTS agent: sims={mcts_sims}, "
                  f"depth={'inf' if mcts_depth is None else mcts_depth}, "
                  f"leaf={mcts_leaf}, dets={mcts_dets}")
        else:
            raise ValueError(f"Unknown agent token '{tok}'. Use: ppo, ppo2, bc, random, ava, mcts")

    if len(agents) != 3:
        raise ValueError(f"Need exactly 3 agents for a 3-player game, got {len(agents)}")

    # Evaluation mode for every torch module: without this, nn.Module agents
    # keep training=True and training-only behavior (e.g. AVA's ε-exploration)
    # silently contaminates evaluation results.
    for a in agents:
        if isinstance(a, torch.nn.Module):
            a.eval()
    return agents


# ── single episode ────────────────────────────────────────────────────────────

def _default_action(mask) -> int:
    """Minimal-intervention legal action: pass (15) if legal, else lowest index."""
    return 15 if mask[15] > 0.5 else int(np.where(mask > 0.5)[0][0])


def run_episode(agents: list, seed: int | None, device: str,
                log_roles: bool = False, env_mode: str = 'standard',
                greedy: bool = False, egocentric: bool = True,
                obs_mode: str = 'full', game_config=None,
                lesion_seats: set | None = None) -> dict:
    env = make_env(env_mode=env_mode, egocentric=egocentric, obs_mode=obs_mode,
                   game_config=game_config)
    env.reset(seed=seed)
    ep_steps = 0
    # role_counts[player_idx][role_idx] tallied when action <= 7 (role selection)
    role_counts = [[0] * 8 for _ in range(3)] if log_roles else None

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

        p_idx  = env.unwrapped.agent_name_mapping[agent_name]
        agent  = agents[p_idx]

        # AOE-channel lesion: inside another player's role phase, replace this
        # seat's decision with the minimal legal action. The environment,
        # opponents and material inflow are untouched — only the ability to
        # EXERCISE granted opportunities is removed (same-game contrast).
        if lesion_seats and p_idx in lesion_seats:
            game = env.unwrapped.game
            if (game.current_phase != Phase.END_ROUND
                    and game.active_role_player_idx() != p_idx):
                env.step(_default_action(obs["action_mask"]))
                ep_steps += 1
                continue

        if hasattr(agent, "set_env"):
            agent.set_env(env.unwrapped)

        with torch.no_grad():
            if isinstance(agent, PPOAgent):
                action_t, _, _, _ = agent.get_action_and_value(
                    obs_t, mask_t, deterministic=greedy)
            else:
                action_t, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
        action = int(action_t.item())

        if log_roles and action <= 7:
            role_counts[p_idx][action] += 1

        env.step(action)
        ep_steps += 1

    base    = env.unwrapped
    scores  = base.game.get_scores()
    best_vp = max(s[0] for s in scores)
    best_tb = max(s[1] for s in scores if s[0] == best_vp)
    winners = [i for i, s in enumerate(scores)
               if s[0] == best_vp and s[1] == best_tb]

    result = {
        "winner":    winners[0] if len(winners) == 1 else -1,
        "winners":   winners,
        "total_vp":  [s[0] for s in scores],
        "ep_steps":  ep_steps,
        # Per-game process metrics (role selections by round, per-player VP
        # split / goods / doubloons) — seat-indexed, persisted via --game_log.
        "episode_metrics": getattr(base, "episode_metrics", None),
    }
    if log_roles:
        result["role_counts"] = role_counts
    return result


# ── main evaluation ───────────────────────────────────────────────────────────

SEATINGS = list(itertools.permutations(range(3)))  # 6 agent→seat assignments


def evaluate(agents: list, n_games: int, tokens: list[str],
             device: str, seed_offset: int, log_roles: bool = False,
             env_mode: str = 'standard', greedy: bool = False,
             egocentric: bool = True, obs_mode: str = 'full',
             rotate_seats: bool = False, paired_decks: bool = False,
             game_config=None, game_log_path: str | None = None,
             provenance: dict | None = None,
             lesion_agents: set | None = None) -> dict:
    """
    rotate_seats=True cycles the agent→seat assignment over all 6 permutations
    (chosen by seed % 6, so shards stay balanced), and reports win rates PER
    AGENT rather than per seat. Without it, agent k always sits in seat k, and
    any seat asymmetry — in Puerto Rico, chiefly who acts immediately after
    whom — is folded into the agent comparison.

    paired_decks=True (Protocol v2, requires rotate_seats) replays each deck
    under all 6 seatings: env_seed = seed_offset + g//6, permutation = g%6.
    Seat-assignment contrasts then share decks — a free variance reduction.
    Shards must offset seed_offset in units of n_games//6 decks.

    game_log_path: if set, appends one JSON line per game (header line first)
    with seating, seeds, outcomes, and the env's episode_metrics.
    """
    if paired_decks and not rotate_seats:
        raise ValueError("--paired_decks requires --rotate_seats")
    n_agents = len(agents)
    wins   = [0.0] * n_agents        # indexed by AGENT, not seat
    vps    = [[] for _ in range(n_agents)]
    seat_wins  = [0.0] * n_agents    # indexed by seat, for the fairness check
    seat_games = [0] * n_agents
    ep_lens = []
    tie_games = 0
    role_totals = [[0] * 8 for _ in range(n_agents)] if log_roles else None

    log_f = None
    if game_log_path:
        log_f = open(game_log_path, "a")
        header = {"type": "header", "tokens": tokens, "n_games": n_games,
                  "seed_offset": seed_offset, "rotate_seats": rotate_seats,
                  "paired_decks": paired_decks, "env_mode": env_mode,
                  "greedy": greedy, "obs_mode": obs_mode}
        if provenance:
            header.update(provenance)
        log_f.write(json.dumps(header) + "\n")

    t0 = time.time()
    for g in range(n_games):
        if paired_decks:
            # Protocol v2: same deck (env seed) replayed under all 6 seatings.
            seed = seed_offset + g // len(SEATINGS)
            perm_idx = g % len(SEATINGS)
        else:
            seed = g + seed_offset
            perm_idx = seed % len(SEATINGS)
        # seating[seat] = agent index occupying that seat
        seating = list(SEATINGS[perm_idx]) if rotate_seats else list(range(n_agents))
        seated = [agents[a] for a in seating]

        # lesion is specified per AGENT; translate to the seats it occupies
        lesion_seats = ({seat for seat, a in enumerate(seating) if a in lesion_agents}
                        if lesion_agents else None)
        # obs_mode, when given per agent, likewise needs translating to seats
        obs_mode_seat = ([obs_mode[a] for a in seating]
                         if isinstance(obs_mode, (list, tuple)) else obs_mode)
        stats = run_episode(seated, seed, device, log_roles=log_roles,
                            env_mode=env_mode, greedy=greedy,
                            egocentric=egocentric, obs_mode=obs_mode_seat,
                            game_config=game_config, lesion_seats=lesion_seats)
        if log_f is not None:
            log_f.write(json.dumps({
                "type": "game", "g": g, "env_seed": seed,
                "perm": perm_idx if rotate_seats else None,
                "seating": seating,
                "agents_by_seat": [tokens[a] for a in seating],
                "winners_seat": stats["winners"],
                "winners_agent": [seating[w] for w in stats["winners"]],
                "total_vp_seat": stats["total_vp"],
                "ep_steps": stats["ep_steps"],
                "episode_metrics": stats.get("episode_metrics"),
            }) + "\n")
        # Tie rule unified with the reward definition: every player sharing
        # first place counts a full win (so win rates can sum to >1 on ties).
        if len(stats["winners"]) > 1:
            tie_games += 1
        for w in stats["winners"]:
            wins[seating[w]] += 1.0
            seat_wins[w] += 1.0
        for seat, vp in enumerate(stats["total_vp"]):
            vps[seating[seat]].append(vp)
        for seat in range(n_agents):
            seat_games[seat] += 1
        ep_lens.append(stats["ep_steps"])
        if log_roles:
            for seat in range(n_agents):
                for r in range(8):
                    role_totals[seating[seat]][r] += stats["role_counts"][seat][r]

        if (g + 1) % max(1, n_games // 10) == 0:
            elapsed = time.time() - t0
            print(f"  {g+1}/{n_games} games | elapsed {elapsed:.0f}s")

    if log_f is not None:
        log_f.close()

    elapsed = time.time() - t0
    win_rates = [w / n_games for w in wins]
    ci        = [wilson_ci(int(round(w)), n_games) for w in wins]

    result = {
        "n_games":     n_games,
        "tokens":      tokens,
        "rotate_seats": rotate_seats,
        "paired_decks": paired_decks,
        "lesion_agents": sorted(lesion_agents) if lesion_agents else [],
        "win_rates":   win_rates,
        "win_ci_95":   ci,
        "tie_games":   tie_games,
        "mean_vp":     [float(np.mean(v)) for v in vps],
        "std_vp":      [float(np.std(v))  for v in vps],
        "mean_ep_len": float(np.mean(ep_lens)),
        "std_ep_len":  float(np.std(ep_lens)),
        "elapsed_s":   round(elapsed, 1),
        # Seat-level win rates: under rotation these mix all agents, so a
        # departure from 1/3 measures seat advantage itself.
        "seat_win_rates": [seat_wins[s] / max(1, seat_games[s]) for s in range(n_agents)],
    }
    if log_roles:
        role_names = [r.name for r in Role]
        result["role_distributions"] = [
            {role_names[r]: role_totals[p][r] for r in range(len(role_names))}
            for p in range(n_agents)
        ]
    return result


def print_results(result: dict):
    tokens    = result["tokens"]
    win_rates = result["win_rates"]
    ci        = result["win_ci_95"]
    mean_vp   = result["mean_vp"]
    std_vp    = result["std_vp"]

    print(f"\n{'='*60}")
    print(f"  Evaluation: {result['n_games']} games")
    print(f"{'='*60}")
    rotated = result.get("rotate_seats", False)
    label = "agent" if rotated else "player"
    print(f"\n  Win rates (95% CI, Wilson)"
          f"{'  — seats rotated over all 6 permutations' if rotated else ''}:")
    for i, tok in enumerate(tokens):
        lo, hi = ci[i]
        margin = (hi - lo) / 2
        print(f"    {label}_{i} [{tok:<6}] : {win_rates[i]:.3f} ± {margin:.3f}"
              f"  [{lo:.3f}, {hi:.3f}]")

    if "seat_win_rates" in result:
        seats = "  ".join(f"seat{s}={w:.3f}" for s, w in enumerate(result["seat_win_rates"]))
        note = " (mixes all agents → deviation from 0.333 = seat advantage)" if rotated else ""
        print(f"\n  Seat win rates: {seats}{note}")

    print(f"\n  Mean VP ± std:")
    for i, tok in enumerate(tokens):
        print(f"    player_{i} [{tok:<6}] : {mean_vp[i]:.1f} ± {std_vp[i]:.1f}")

    print(f"\n  Mean game length : {result['mean_ep_len']:.1f} ± {result['std_ep_len']:.1f} steps")
    print(f"  Elapsed          : {result['elapsed_s']:.1f}s")

    total_wr  = sum(win_rates)
    tie_games = result.get("tie_games", 0)
    # With tie-as-win-for-all, each tied game adds >=1 extra win to the sum.
    status = "✓" if total_wr >= 1.0 - 0.01 and \
        (total_wr - 1.0) * result["n_games"] <= 2 * tie_games + 0.01 else "✗  MISMATCH"
    print(f"\n  Sum of win rates : {total_wr:.3f}  {status}"
          f"  (tie games: {tie_games})")
    print(f"{'='*60}\n")

    nan_check = (
        any(math.isnan(w) for w in win_rates) or
        any(math.isnan(v) for v in mean_vp)
    )
    if nan_check:
        print("  WARNING: NaN values detected in results!")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Puerto Rico Agent Evaluation")
    p.add_argument("--checkpoint", type=str, default="",
                   help="Path to PPO checkpoint (.pt), required if 'ppo' is in --agents")
    p.add_argument("--checkpoint2", type=str, default=None,
                   help="Second PPO checkpoint for head-to-head comparison (used with ppo2 token)")
    p.add_argument("--agents", nargs=3, default=["ppo", "random", "random"],
                   metavar="AGENT",
                   help="3 agent tokens: ppo | ppo2 | bc | random | ava | mcts")
    p.add_argument("--checkpoint_bc", type=str, default="results/bc/bc_ava.pt",
                   help="BC checkpoint (.pt), used with the 'bc' token")
    p.add_argument("--n_games",    type=int, default=1000)
    p.add_argument("--device",     type=str, default="auto")
    p.add_argument("--seed",       type=int, default=0,
                   help="Seed offset for episode RNG")
    p.add_argument("--out_dir",    type=str, default="results",
                   help="Directory for output JSON")
    p.add_argument("--mcts_sims",  type=int, default=200,
                   help="MCTS simulation budget per move (used when 'mcts' token present)")
    p.add_argument("--mcts_depth", type=int, default=100,
                   help="MCTS max rollout depth in total decisions; "
                        "0 or negative = no cap (rollout to game end)")
    p.add_argument("--mcts_dets", type=int, default=1,
                   help="Root determinizations K (PIMC voting): K trees of "
                        "sims/K simulations each, root visits summed. "
                        "1 = single-determinization baseline")
    p.add_argument("--mcts_leaf", type=str, default="sign",
                   choices=["sign", "margin", "avah"],
                   help="Truncation leaf eval: sign (baseline rank), "
                        "margin (tanh VP margin /10), avah (rank over AVA H(s))")
    p.add_argument("--log_roles",  action="store_true",
                   help="Track and save role selection distributions per player")
    p.add_argument("--env_mode",   type=str, default="standard",
                   choices=["standard", "aoe_ablation"],
                   help="standard: original PR; aoe_ablation: selector-only phases")
    p.add_argument("--eval_greedy", action="store_true",
                   help="PPO agents act greedily (argmax over masked logits) "
                        "instead of sampling from the policy")
    p.add_argument("--legacy_obs", action="store_true",
                   help="Use the legacy absolute (non-egocentric) observation "
                        "layout, for checkpoints trained before the egocentric fix")
    p.add_argument("--obs_mode", type=str, default="full",
                   help="Wrapper observation mode; must match the PPO "
                        "checkpoint's training obs_mode (C2 cells). Accepts a "
                        "comma-separated list in AGENT-TOKEN order to mix modes "
                        "in one game (masking is per observer), e.g. "
                        "'self_only,full,full'.")
    p.add_argument("--rotate_seats", action="store_true",
                   help="Cycle the agent→seat assignment over all 6 "
                        "permutations (seed %% 6) and report win rates per "
                        "AGENT. Removes seat advantage — notably who acts "
                        "immediately after whom — from the comparison")
    p.add_argument("--paired_decks", action="store_true",
                   help="Protocol v2 seeding (requires --rotate_seats): each "
                        "deck seed is replayed under all 6 seatings "
                        "(env_seed = seed + g//6, permutation = g%%6)")
    p.add_argument("--curriculum_stage", type=int, default=0,
                   choices=[0, 1, 2, 3],
                   help="Curriculum supply-override stage (0/3 = full game); "
                        "must match the checkpoint's training stage")
    p.add_argument("--lesion", type=int, nargs="*", default=None,
                   help="Agent indices whose decisions inside OTHER players' "
                        "role phases are replaced by the minimal legal action "
                        "(AOE-channel lesion; same-game contrast)")
    p.add_argument("--game_log", action="store_true",
                   help="Write per-game JSONL (seating, seeds, outcome, "
                        "episode_metrics) next to the result JSON")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Agents: {args.agents}")

    # Agent-side RNGs (policy sampling, RandomBot draws) — the env engine has
    # its own per-game RNG seeded via reset(seed=...), decoupled from these.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.rotate_seats and args.n_games % 6 != 0:
        print(f"WARNING: n_games={args.n_games} is not a multiple of 6 — "
              f"seat permutations will be unbalanced.")

    from configs.curriculum import get_stage_config
    game_config = get_stage_config(args.curriculum_stage)

    os.makedirs(args.out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    game_log_path = (os.path.join(args.out_dir, f"games_{ts}.jsonl")
                     if args.game_log else None)
    try:
        import subprocess
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, cwd=ROOT,
                                timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    provenance = {
        "commit": commit, "argv": sys.argv[1:],
        "curriculum_stage": args.curriculum_stage,
        "checkpoint": args.checkpoint, "checkpoint2": args.checkpoint2,
        "checkpoint_bc": args.checkpoint_bc,
        "mcts_sims": args.mcts_sims, "mcts_depth": args.mcts_depth,
        "mcts_dets": args.mcts_dets, "mcts_leaf": args.mcts_leaf,
    }

    agents = build_agents(args.agents, args.checkpoint, device,
                          mcts_sims=args.mcts_sims, mcts_depth=args.mcts_depth,
                          checkpoint2=args.checkpoint2, seed=args.seed,
                          checkpoint_bc=args.checkpoint_bc,
                          mcts_dets=args.mcts_dets, mcts_leaf=args.mcts_leaf)
    result = evaluate(agents, args.n_games, args.agents, device, args.seed,
                      log_roles=args.log_roles, env_mode=args.env_mode,
                      greedy=args.eval_greedy, egocentric=not args.legacy_obs,
                      obs_mode=(args.obs_mode.split(',') if ',' in args.obs_mode
                                else args.obs_mode),
                      rotate_seats=args.rotate_seats,
                      paired_decks=args.paired_decks, game_config=game_config,
                      game_log_path=game_log_path, provenance=provenance,
                      lesion_agents=set(args.lesion) if args.lesion else None)
    result["eval_greedy"] = args.eval_greedy
    result["egocentric_obs"] = not args.legacy_obs
    result["obs_mode"] = args.obs_mode
    result["curriculum_stage"] = args.curriculum_stage
    result["provenance"] = provenance
    print_results(result)

    out_path = os.path.join(args.out_dir, f"eval_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Results saved → {out_path}")

    if args.log_roles:
        roles_path = os.path.join(args.out_dir, f"roles_{ts}.json")
        roles_data = {
            "tokens": args.agents,
            "role_distributions": result["role_distributions"],
        }
        with open(roles_path, "w") as f:
            json.dump(roles_data, f, indent=2)
        print(f"  Role distributions → {roles_path}")


if __name__ == "__main__":
    main()
