"""
xi_measure.py — Direct Ξ measurement (E3, revision plan v3 / PREREG addendum A3).

Estimand — same-state counterfactual contrast (NOT utils/rsaa's before/after
delta, which is a temporal difference with expectation 0 under any consistent
value estimator):

  From the state s where selector i is ABOUT to choose role r (snapshot taken
  BEFORE the role-selection step — this engine executes phase-START effects
  such as Mayor colonist hand-out and Craftsman production inside that step,
  so a post-step snapshot would already carry the standard-rules effects),
  both branches take the SAME recorded role action and complete the phase:
      REAL: standard engine rules
      CF  : selector-only rules (AOEAblationGame semantics, class-rebound
            onto the deepcopy BEFORE the role step — same state, different
            phase dynamics incl. phase-start effects)
  with common random numbers (same determinization seed, same proxy-policy
  seed), then estimate every player's value at the resulting states with K
  paired proxy rollouts to game end:

      Ξ̂_j(s, r) = V̂_j(REAL) − V̂_j(CF)          for non-selectors j.

  Scales: win-share (via the terminal winner-share rule) and final VP.

--smoke (W0): 50 standard-env states, K=24, plus the A3 null checks:
  pairing null   — CF branch replaced by a second REAL branch, shared CRN
                   → Ξ̂ must be EXACTLY 0 (plumbing check)
  ablation null  — states collected inside the ablation env (both branches
                   selector-only), independent rollout seeds
                   → Ξ̂ ≈ 0 within Monte-Carlo noise (calibration check)

Smoke numbers are estimator-validation only and are never quoted as results.
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from agents.action_value_agent import ActionValueAgent
from agents.mcts_agent import _winner_shares
from configs.constants import Phase
from env.aoe_ablation_engine import AOEAblationGame
from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper

N_PLAYERS = 3
ROLE_NAMES = {0: "Settler", 1: "Mayor", 2: "Builder",
              3: "Craftsman", 4: "Trader", 5: "Captain"}


def _make_env(env_mode: str, game_config=None):
    if env_mode == "aoe_ablation":
        from env.aoe_ablation_env import AOEAblationEnv
        return CleanRLAECWrapper(AOEAblationEnv(num_players=3, random_seed_mode=True,
                                                game_config=game_config))
    return CleanRLAECWrapper(PuertoRicoEnv(num_players=3, random_seed_mode=True,
                                           game_config=game_config))


def _determinize(env, seed: int) -> None:
    """Reseed engine RNG + reshuffle the face-down deck (mcts_agent pattern)."""
    game = env.unwrapped.game
    game.rng = random.Random(seed)
    game.rng.shuffle(game.plantation_stack)


# ── proxy-policy ladder (A3-S): the rollout/phase policy defines WHOSE value
# the externality is measured in. Set via set_rollout_policy() before use.
# Two DISTINCT roles a policy plays in this estimator, deliberately separable:
#   _ROLLOUT_POLICY  — the YARDSTICK: rolls out to game end and defines V̂.
#                      Fixed across every published number (A3-S rev 2).
#   _HARVEST_POLICY  — the SUBJECT: takes the non-selectors' granted decisions
#                      inside the phase. Varying this with the yardstick held
#                      fixed is what makes ladder rungs comparable; the first
#                      ladder run varied both at once, so its rungs were not on
#                      a common scale.
_ROLLOUT_POLICY = "ava_eps"
_HARVEST_POLICY = None     # None → same as _ROLLOUT_POLICY (legacy behavior)
_PPO_STATE = None          # champion state_dict, shared to workers via fork
_CKPT_STATES: dict = {}    # rev4: path → state_dict for ppo:<path> rungs
_AGENT_CACHE: dict = {}    # rev4: kind → built PPO agent (see _build_policy)


def _build_ppo(kind: str):
    from agents.ppo_agent import PPOAgent
    a = PPOAgent(obs_dim=293, action_dim=200)
    a.load_state_dict(_PPO_STATE if kind == "ppo" else _CKPT_STATES[kind[4:]])
    a.eval()
    return a


def set_rollout_policy(name: str, champion_ckpt: str | None = None,
                       harvest: str | None = None) -> None:
    global _ROLLOUT_POLICY, _HARVEST_POLICY, _PPO_STATE
    _ROLLOUT_POLICY = name
    _HARVEST_POLICY = harvest
    _AGENT_CACHE.clear()   # "ppo" would otherwise pin a stale --champion
    if "ppo" in (name, harvest) and champion_ckpt:
        _PPO_STATE = torch.load(champion_ckpt, map_location="cpu")["model_state"]
    # rev4: load ppo:<path> rungs in the PARENT so fork() shares one copy.
    for tok in (name, harvest):
        if tok and tok.startswith("ppo:") and tok[4:] not in _CKPT_STATES:
            _CKPT_STATES[tok[4:]] = torch.load(
                tok[4:], map_location="cpu")["model_state"]


def _rung_slug(rung: str) -> str:
    """Filesystem-safe rung label ('mcts:800' → 'mcts800')."""
    if rung.startswith("mcts:"):
        return "mcts" + rung.split(":", 1)[1].replace(":", "d")
    if rung.startswith("ppo:"):
        path = rung[4:]
        run = os.path.basename(os.path.dirname(os.path.dirname(path)))
        return f"ppo_{run}_{os.path.basename(path).replace('.pt', '')}"
    return rung


class _SeededRandomBot:
    """
    Uniform-random over the mask with a PRIVATE seeded RNG.

    agents.heuristic_bots.RandomBot draws from the global torch RNG, so paired
    branches consume different streams and CRN breaks (caught by the Craftsman
    placebo: |Ξ_choice| = 4.6 instead of 0 on the first ladder run). RandomBot
    itself is left untouched — it is pinned by the replay fingerprint and used
    by every published baseline.
    """

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def get_action_and_value(self, obs_t, mask_t, action=None):
        mask = mask_t.squeeze(0).cpu().numpy()
        valid = np.where(mask > 0.5)[0]
        a = int(self._rng.choice(valid)) if len(valid) else 15
        z = torch.zeros(1, dtype=torch.float32)
        return torch.tensor([a], dtype=torch.long), z, z, z


def make_harvester(seed: int):
    """Non-selector actor inside the phase (the SUBJECT of the ladder)."""
    return _build_policy(_HARVEST_POLICY or _ROLLOUT_POLICY, seed)


def make_proxy(seed: int):
    """Yardstick actor: rollouts and the selector's own phase decisions."""
    return _build_policy(_ROLLOUT_POLICY, seed)


def _build_policy(kind: str, seed: int):
    # Per-process cache, PPO rungs ONLY. A greedy PPO policy ignores `seed`
    # entirely (argmax over masked logits, no RNG), so one instance per
    # checkpoint is behaviourally identical to rebuilding it per rollout —
    # and rebuilding cost real time: with PPO as the yardstick, make_proxy()
    # fires 3x per rollout, i.e. ~860k constructions per rung, which is why
    # the rev4 yardstick replication ran ~7x slower than the AVA-yardstick
    # ladder (5,879s vs 847s). AVA and MCTS are deliberately NOT cached:
    # both carry seeded private RNGs whose per-instance state is what makes
    # the paired branches share common random numbers.
    if kind == "ppo" or kind.startswith("ppo:"):
        hit = _AGENT_CACHE.get(kind)
        if hit is None:
            hit = _AGENT_CACHE[kind] = _build_ppo(kind)
        return hit
    if kind == "random":
        return _SeededRandomBot(seed)
    if kind == "ava_greedy":
        a = ActionValueAgent(seed=seed)
        a.eval()                      # epsilon off
        return a
    if kind.startswith("mcts:"):    # rev4: same-algorithm search-budget ladder
        # E1 budget-axis settings: depth = inf, sign leaf, single
        # determinization (locked decision (5)). Private RNG per instance
        # keeps the paired branches on common random numbers.
        from agents.mcts_agent import MCTSAgent
        return MCTSAgent(num_simulations=int(kind.split(":", 1)[1]),
                         max_rollout_depth=None, seed=seed,
                         num_determinizations=1)
    return ActionValueAgent(seed=seed)  # ava_eps (default, epsilon=0.1)


def _proxy_action(env, agent, device="cpu") -> int:
    ag = env.agent_selection
    obs = env.observe(ag)
    obs_t = torch.FloatTensor(obs["observation"].astype(np.float32)).unsqueeze(0)
    mask_t = torch.FloatTensor(obs["action_mask"].astype(np.float32)).unsqueeze(0)
    if hasattr(agent, "set_env"):
        agent.set_env(env.unwrapped)
    from agents.ppo_agent import PPOAgent
    with torch.no_grad():
        if isinstance(agent, PPOAgent):
            a_t, _, _, _ = agent.get_action_and_value(obs_t, mask_t,
                                                      deterministic=True)
        else:
            a_t, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
    return int(a_t.item())


def _skip_dead(env) -> None:
    while env.agents:
        ag = env.agent_selection
        if env.terminations.get(ag, False) or env.truncations.get(ag, False):
            env.step(None)
        else:
            break


def _default_action(env) -> int:
    """Locked (b) semantics: pass (15) if legal, else lowest-index valid."""
    mask = env.observe(env.agent_selection)["action_mask"]
    valid = np.where(mask > 0.5)[0]
    return 15 if mask[15] > 0.5 else int(valid[0])


def _run_phase(env, proxy_seed: int, selector: int, default_nonsel: bool = False):
    """
    Play until the current role phase completes (engine back at END_ROUND) or
    the game ends. default_nonsel=True forces non-selectors onto the locked
    default action (Ξ_choice counterfactual); the selector always plays the
    proxy. Returns (env, n_nonselector_decisions, n_steps).
    """
    # Per-player proxy instances: the selector's ε-stream stays identical
    # across branches even when non-selector consultations differ (CRN).
    proxies = {i: (make_proxy(proxy_seed * 10 + i) if i == selector
                   else make_harvester(proxy_seed * 10 + i))
               for i in range(N_PLAYERS)}
    game = env.unwrapped.game
    nonsel, steps = 0, 0
    while env.agents and game.current_phase != Phase.END_ROUND:
        _skip_dead(env)
        if not env.agents:
            break
        p_idx = env.unwrapped.agent_name_mapping[env.agent_selection]
        if p_idx != selector:
            nonsel += 1
            action = _default_action(env) if default_nonsel \
                else _proxy_action(env, proxies[p_idx])
        else:
            action = _proxy_action(env, proxies[p_idx])
        env.step(action)
        steps += 1
        game = env.unwrapped.game
    return env, nonsel, steps


def _rollout_values(env, K: int, seed_base: int) -> tuple[np.ndarray, np.ndarray]:
    """K proxy rollouts to game end → (mean win-shares, mean final VPs)."""
    shares = np.zeros(N_PLAYERS)
    vps = np.zeros(N_PLAYERS)
    for k in range(K):
        sim = copy.deepcopy(env)
        _determinize(sim, seed_base + k)
        proxies = {i: make_proxy((seed_base + k) * 10 + i)
                   for i in range(N_PLAYERS)}
        while sim.agents:
            _skip_dead(sim)
            if not sim.agents:
                break
            p = sim.unwrapped.agent_name_mapping[sim.agent_selection]
            sim.step(_proxy_action(sim, proxies[p]))
        scores = sim.unwrapped.game.get_scores()
        shares += np.maximum(_winner_shares(scores), 0.0)  # win share in [0,1]
        vps += np.array([s[0] for s in scores], dtype=float)
    return shares / K, vps / K


def collect_states(n_games: int, env_mode: str, seed0: int,
                   game_config=None, seat_agents=None) -> list[dict]:
    """
    Play collection games; snapshot IMMEDIATELY BEFORE every role-selection
    action (game.current_phase == END_ROUND and a role index was picked),
    recording the chosen role so all branches can replay it.
    seat_agents: callable(g) -> list of 3 agents for game g (default ε-AVA×3).
    """
    states = []
    for g in range(n_games):
        env = _make_env(env_mode, game_config=game_config)
        env.reset(seed=seed0 + g)
        agents = (seat_agents(g) if seat_agents
                  else [ActionValueAgent(seed=(seed0 + g) * 10 + i)
                        for i in range(N_PLAYERS)])
        while env.agents:
            _skip_dead(env)
            if not env.agents:
                break
            ag = env.agent_selection
            p_idx = env.unwrapped.agent_name_mapping[ag]
            game = env.unwrapped.game
            selecting = game.current_phase == Phase.END_ROUND
            rnd = int(getattr(game, "round_number", getattr(game, "round", -1)))
            action = _proxy_action(env, agents[p_idx])
            if selecting and action in ROLE_NAMES:
                states.append({
                    "game": g, "role": action, "action": action,
                    "selector": p_idx, "round": rnd,
                    "snapshot": copy.deepcopy(env),
                })
            env.step(action)
    return states


def sample_stratified(states: list[dict], n: int, rng: random.Random) -> list[dict]:
    by_role = defaultdict(list)
    for s in states:
        by_role[s["role"]].append(s)
    picked, roles = [], sorted(by_role)
    while len(picked) < n and any(by_role[r] for r in roles):
        for r in roles:
            if by_role[r] and len(picked) < n:
                picked.append(by_role[r].pop(rng.randrange(len(by_role[r]))))
    return picked


def sample_stratified_full(states: list[dict], n: int, rng: random.Random) -> list[dict]:
    """A3 stratification: role × round tercile, round-robin over cells."""
    rounds = sorted(s["round"] for s in states)
    t1 = rounds[len(rounds) // 3]
    t2 = rounds[2 * len(rounds) // 3]
    terc = lambda r: 0 if r <= t1 else (1 if r <= t2 else 2)
    cells = defaultdict(list)
    for s in states:
        cells[(s["role"], terc(s["round"]))].append(s)
    picked, keys = [], sorted(cells)
    while len(picked) < n and any(cells[k] for k in keys):
        for k in keys:
            if cells[k] and len(picked) < n:
                picked.append(cells[k].pop(rng.randrange(len(cells[k]))))
    return picked


def xi_contrasts(rec: dict, K: int, crn: int) -> dict:
    """
    Full estimator (A3, locked): three CRN-paired branches from the same
    pre-selection state —
      REAL : standard rules, proxy decisions for everyone
      CF_a : selector-only phase (AOEAblationGame, one-phase deviation) → Ξ_total
      CF_b : standard phase, non-selector decisions forced to the locked
             default (pass if legal else lowest index) → Ξ_choice
    Ξ_material = Ξ_total − Ξ_choice. REAL rollouts shared by both contrasts.
    """
    sel = rec["selector"]
    real = copy.deepcopy(rec["snapshot"])
    cfa = copy.deepcopy(rec["snapshot"])
    cfb = copy.deepcopy(rec["snapshot"])
    orig_cls = type(real.unwrapped.game)
    cfa.unwrapped.game.__class__ = AOEAblationGame

    for e in (real, cfa, cfb):
        _determinize(e, crn)
        e.step(rec["action"])
    real, ns_r, len_r = _run_phase(real, crn, sel)
    cfa, ns_a, len_a = _run_phase(cfa, crn, sel)
    cfb, ns_b, len_b = _run_phase(cfb, crn, sel, default_nonsel=True)
    assert ns_a == 0, f"CF_a non-selector acted (role {rec['role']}, {ns_a})"
    cfa.unwrapped.game.__class__ = orig_cls  # one-phase deviation

    v_r, vp_r = _rollout_values(real, K, crn * 1000)
    v_a, vp_a = _rollout_values(cfa, K, crn * 1000)
    v_b, vp_b = _rollout_values(cfb, K, crn * 1000)

    others = [j for j in range(N_PLAYERS) if j != sel]
    return {
        "role": ROLE_NAMES[rec["role"]], "selector": sel, "round": rec["round"],
        "game": rec.get("game", -1),  # source-game id = cluster for H3 SEs
        "phase_len": {"real": len_r, "cf_a": len_a, "cf_b": len_b},
        "nonsel_decisions_real": ns_r,
        "xi_total_win": [float(v_r[j] - v_a[j]) for j in others],
        "xi_total_vp": [float(vp_r[j] - vp_a[j]) for j in others],
        "xi_choice_win": [float(v_r[j] - v_b[j]) for j in others],
        "xi_choice_vp": [float(vp_r[j] - vp_b[j]) for j in others],
        "xi_total_win_sel": float(v_r[sel] - v_a[sel]),
        "xi_choice_win_sel": float(v_r[sel] - v_b[sel]),
    }


# module-level pool state for fork()-based workers
_POOL_STATES: list = []
_POOL_K = 48
_POOL_SEED = 0


def _pool_init():
    torch.set_num_threads(1)


def _pool_worker(i: int) -> dict:
    return xi_contrasts(_POOL_STATES[i], _POOL_K, crn=_POOL_SEED + i)


def xi_for_state(rec: dict, K: int, crn: int, mode: str = "cf") -> dict:
    """
    mode 'cf'      — REAL vs selector-only CF, shared CRN (the estimator)
    mode 'pair0'   — REAL vs REAL, shared CRN (must be exactly 0)
    mode 'abl0'    — both branches as-is (ablation-env states), INDEPENDENT
                     rollout seeds (MC-noise calibration)
    """
    sel = rec["selector"]

    real = copy.deepcopy(rec["snapshot"])
    cf = copy.deepcopy(rec["snapshot"])
    orig_cls = type(cf.unwrapped.game)  # restore target (one-phase deviation)
    if mode == "cf":
        # Rebind BEFORE the role step so phase-start effects (Mayor hand-out,
        # Craftsman production, colonist-ship refill) run selector-only too.
        cf.unwrapped.game.__class__ = AOEAblationGame

    _determinize(real, crn)
    _determinize(cf, crn)
    # Both branches take the SAME recorded role choice.
    real.step(rec["action"])
    cf.step(rec["action"])
    real, ns_r, len_r = _run_phase(real, proxy_seed=crn, selector=sel)
    cf, ns_c, len_c = _run_phase(cf, proxy_seed=crn, selector=sel)
    # ONE-PHASE deviation: after the counterfactual phase completes, the game
    # continues under the ORIGINAL dynamics — restore before the value
    # rollouts, else Ξ̂ conflates the phase effect with "rest-of-game under
    # ablation rules" (the bug the first smoke run exposed).
    cf.unwrapped.game.__class__ = orig_cls
    if mode == "cf":
        assert ns_c == 0, (f"CF branch let a non-selector act "
                           f"(role {rec['role']}, {ns_c} decisions)")

    seed_r = crn * 1000
    seed_c = seed_r if mode != "abl0" else crn * 1000 + 500_000
    v_real, vp_real = _rollout_values(real, K, seed_r)
    v_cf, vp_cf = _rollout_values(cf, K, seed_c)

    xi_w = v_real - v_cf
    xi_vp = vp_real - vp_cf
    others = [j for j in range(N_PLAYERS) if j != sel]
    return {
        "role": ROLE_NAMES[rec["role"]], "selector": sel, "round": rec["round"],
        "phase_len_real": len_r, "phase_len_cf": len_c,
        "nonselector_decisions_real": ns_r,
        "xi_win_nonsel": [float(xi_w[j]) for j in others],
        "xi_vp_nonsel": [float(xi_vp[j]) for j in others],
        "xi_win_selector": float(xi_w[sel]),
        "xi_vp_selector": float(xi_vp[sel]),
    }


def _summarize(rows: list[dict]) -> dict:
    flat_w = [x for r in rows for x in r["xi_win_nonsel"]]
    flat_vp = [x for r in rows for x in r["xi_vp_nonsel"]]
    by_role = defaultdict(list)
    for r in rows:
        by_role[r["role"]].extend(r["xi_win_nonsel"])
    return {
        "n_states": len(rows),
        "n_nonsel_obs": len(flat_w),
        "median_xi_win": float(np.median(flat_w)) if flat_w else None,
        "mean_xi_win": float(np.mean(flat_w)) if flat_w else None,
        "se_xi_win": float(np.std(flat_w) / max(1, len(flat_w)) ** 0.5) if flat_w else None,
        "median_xi_vp": float(np.median(flat_vp)) if flat_vp else None,
        "frac_positive_win": float(np.mean([x > 0 for x in flat_w])) if flat_w else None,
        "median_xi_win_by_role": {k: float(np.median(v)) for k, v in sorted(by_role.items())},
    }


def _full_summary(rows: list[dict]) -> dict:
    def med(xs):
        return float(np.median(xs)) if xs else None

    def se(xs):
        return float(np.std(xs) / max(1, len(xs)) ** 0.5) if xs else None

    out = {"n_states": len(rows)}
    for key in ("xi_total_win", "xi_total_vp", "xi_choice_win", "xi_choice_vp"):
        flat = [x for r in rows for x in r[key]]
        out[key] = {"median": med(flat), "mean": float(np.mean(flat)),
                    "se": se(flat), "n": len(flat),
                    "frac_pos": float(np.mean([x > 0 for x in flat]))}
        by_role = defaultdict(list)
        for r in rows:
            by_role[r["role"]].extend(r[key])
        out[key]["median_by_role"] = {k: med(v) for k, v in sorted(by_role.items())}
    out["xi_material_win_median_by_role"] = {
        k: out["xi_total_win"]["median_by_role"][k]
           - out["xi_choice_win"]["median_by_role"][k]
        for k in out["xi_total_win"]["median_by_role"]}
    craft = [abs(x) for r in rows if r["role"] == "Craftsman"
             for x in r["xi_choice_win"] + r["xi_choice_vp"]]
    out["craftsman_choice_placebo_max_abs"] = max(craft) if craft else None
    out["selector_xi_total_win_mean"] = float(np.mean(
        [r["xi_total_win_sel"] for r in rows]))
    return out


def run_full(args):
    """A3 main measurement: stages per --stages, Pool-parallel."""
    import multiprocessing as mp
    from configs.curriculum import get_stage_config
    from agents.heuristic_bots import RandomBot
    from agents.ppo_agent import PPOAgent

    global _POOL_STATES, _POOL_K, _POOL_SEED
    os.makedirs(args.out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    # Official convention (A3-S rev2): every published Xi is Xi(pi_ref);
    # harvest policy = reference (self-consistent measurement).
    set_rollout_policy(args.reference, args.champion)
    print(f"[full] yardstick = harvest = {args.reference}")

    torch.manual_seed(args.seed)  # PPO sampling in collection → reproducible
    np.random.seed(args.seed)
    ppo = None
    if 3 in args.stage_list:
        ckpt = torch.load(args.champion, map_location="cpu")
        ppo = PPOAgent(obs_dim=293, action_dim=200)
        ppo.load_state_dict(ckpt["model_state"])
        ppo.eval()

    def stage3_comps(g):
        ava = lambda i: ActionValueAgent(seed=(args.seed + g) * 10 + i)
        comps = [
            lambda: [ppo, ava(1), ava(2)],
            lambda: [ava(0), ppo, RandomBot()],
            lambda: [RandomBot(), ava(1), ppo],
            lambda: [ava(0), ava(1), ava(2)],
        ]
        return comps[g % 4]()

    role_filter = None
    if args.roles:
        inv = {v: k for k, v in ROLE_NAMES.items()}
        role_filter = {inv[r.strip()] for r in args.roles.split(",")}

    for stage in args.stage_list:
        t0 = time.time()
        cfg = get_stage_config(stage)
        n_target = args.n_states if stage == 3 else args.n_states_stage
        frac = (len(role_filter) / 6) if role_filter else 1.0
        n_games = max(10, int(n_target / (30 * frac)))
        print(f"[stage {stage}] collecting from {n_games} games"
              f"{' (roles ' + args.roles + ')' if role_filter else ''}...")
        pool_states = collect_states(
            n_games, "standard", args.seed + stage * 1000, game_config=cfg,
            seat_agents=(stage3_comps if stage == 3 else None))
        if role_filter:
            pool_states = [s for s in pool_states if s["role"] in role_filter]
        rng = random.Random(args.seed + stage)
        states = sample_stratified_full(pool_states, n_target, rng)
        print(f"[stage {stage}] {len(pool_states)} candidates → {len(states)} "
              f"states; estimating with K={args.K}, {args.workers} workers...")

        _POOL_STATES = states
        _POOL_K = args.K
        _POOL_SEED = args.seed + stage * 100_000
        with mp.Pool(args.workers, initializer=_pool_init) as pool:
            rows = pool.map(_pool_worker, range(len(states)))

        summary = _full_summary(rows)
        out = {"protocol": "A3 full measurement (locked db7d77e), A3-S rev2 convention",
               "stage": stage, "K": args.K, "seed": args.seed,
               "reference_policy": args.reference,
               "roles": args.roles or "all",
               "champion": args.champion if stage == 3 else None,
               "summary": summary, "rows": rows,
               "elapsed_s": round(time.time() - t0, 1)}
        path = os.path.join(args.out_dir, f"xi_stage{stage}_{ts}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        s = summary
        print(f"[stage {stage}] Ξ_total win median={s['xi_total_win']['median']:+.4f} "
              f"mean={s['xi_total_win']['mean']:+.4f} (SE {s['xi_total_win']['se']:.4f}) "
              f"| Ξ_choice mean={s['xi_choice_win']['mean']:+.4f} "
              f"| craftsman placebo max|Ξ_choice|={s['craftsman_choice_placebo_max_abs']} "
              f"| selector Ξ_total={s['selector_xi_total_win_mean']:+.4f} "
              f"| {out['elapsed_s']}s → {path}")


def run_ladder(args):
    """
    A3-S: same stage-3 state bank, four proxy-strength rungs. Ξ_choice should
    rise with policy strength (Builder/Captain sign flip predicted); Ξ_material
    should stay flat; Craftsman Ξ_choice must stay exactly 0 at every rung.
    """
    import multiprocessing as mp
    from agents.heuristic_bots import RandomBot
    from agents.ppo_agent import PPOAgent
    global _POOL_STATES, _POOL_K, _POOL_SEED

    os.makedirs(args.out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt = torch.load(args.champion, map_location="cpu")
    ppo = PPOAgent(obs_dim=293, action_dim=200)
    ppo.load_state_dict(ckpt["model_state"])
    ppo.eval()

    def comps(g):
        ava = lambda i: ActionValueAgent(seed=(args.seed + g) * 10 + i)
        table = [lambda: [ppo, ava(1), ava(2)],
                 lambda: [ava(0), ppo, RandomBot()],
                 lambda: [RandomBot(), ava(1), ppo],
                 lambda: [ava(0), ava(1), ava(2)]]
        return table[g % 4]()

    n_games = max(10, int(args.n_states / 30))
    print(f"[ladder] collecting shared state bank from {n_games} games...")
    pool_states = collect_states(n_games, "standard", args.seed + 3000,
                                 seat_agents=comps)
    states = sample_stratified_full(pool_states, args.n_states,
                                    random.Random(args.seed))
    print(f"[ladder] {len(pool_states)} candidates → {len(states)} states "
          f"(shared by all rungs)")

    _POOL_STATES = states
    _POOL_K = args.K
    _POOL_SEED = args.seed + 900_000
    for rung in args.rung_list:
        t0 = time.time()
        # A3-S rev 2: the yardstick is FIXED (args.reference); only the
        # harvesting policy varies across rungs, so rungs share one scale.
        set_rollout_policy(args.reference, args.champion, harvest=rung)
        with mp.Pool(args.workers, initializer=_pool_init) as pool:
            rows = pool.map(_pool_worker, range(len(states)))
        summary = _full_summary(rows)
        slug = _rung_slug(rung)
        out = {"protocol": "A3-S rev2 harvest ladder (fixed yardstick)",
               "rung": rung, "rung_slug": slug,
               "reference_policy": args.reference, "K": args.K, "seed": args.seed,
               "n_states": len(states), "summary": summary, "rows": rows,
               "elapsed_s": round(time.time() - t0, 1)}
        with open(os.path.join(args.out_dir, f"xi_rung_{slug}_{ts}.json"), "w") as f:
            json.dump(out, f, indent=2)
        s = summary
        print(f"[{slug:>10}] Ξ_total VP={s['xi_total_vp']['mean']:+.3f} "
              f"| Ξ_choice VP={s['xi_choice_vp']['mean']:+.3f} "
              f"(SE {s['xi_choice_vp']['se']:.3f}) "
              f"| craftsman placebo={s['craftsman_choice_placebo_max_abs']} "
              f"| {out['elapsed_s']}s")
        by = s['xi_choice_vp']['median_by_role']
        print(f"             choice by role: "
              + " ".join(f"{k[:4]}={v:+.2f}" for k, v in sorted(by.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="W0 validation run")
    ap.add_argument("--ladder", action="store_true",
                    help="A3-S proxy-strength ladder over a shared state bank")
    ap.add_argument("--rungs", type=str,
                    default="random,ava_eps,ava_greedy,ppo",
                    help="harvesting policies to sweep (the SUBJECT)")
    ap.add_argument("--reference", type=str, default="ava_greedy",
                    help="fixed yardstick policy for all rollouts (the "
                         "INSTRUMENT); every published Xi is Xi(pi_ref)")
    ap.add_argument("--full", action="store_true",
                    help="A3 main measurement (post-lock)")
    ap.add_argument("--n_states", type=int, default=50)
    ap.add_argument("--n_states_stage", type=int, default=300,
                    help="per-stage state count for stages 1/2 (--full)")
    ap.add_argument("--K", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", type=str, default="3",
                    help="comma list from {1,2,3}; 3 = full standard game")
    ap.add_argument("--roles", type=str, default="",
                    help="optional comma list of role names to target "
                         "(e.g. 'Builder') — supplementary runs only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--champion", type=str,
                    default="results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt")
    ap.add_argument("--out_dir", type=str, default="results/xi_smoke")
    args = ap.parse_args()
    if args.ladder:
        args.rung_list = [r.strip() for r in args.rungs.split(",")]
        run_ladder(args)
        return
    if args.full:
        args.stage_list = [int(s) for s in args.stages.split(",")]
        run_full(args)
        return
    if not args.smoke:
        ap.error("choose --smoke (validation) or --full (A3 main measurement)")

    rng = random.Random(args.seed)
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    print("collecting standard-env states...")
    pool = collect_states(n_games=4, env_mode="standard", seed0=args.seed)
    states = sample_stratified(pool, args.n_states, rng)
    print(f"  {len(pool)} candidates → {len(states)} sampled "
          f"({time.time()-t0:.0f}s)")

    print("estimator pass (REAL vs selector-only CF, shared CRN)...")
    rows = [xi_for_state(s, args.K, crn=args.seed + i, mode="cf")
            for i, s in enumerate(states)]

    print("null 2 — pairing (REAL vs REAL, shared CRN, must be exactly 0)...")
    pair_rows = [xi_for_state(s, args.K, crn=900 + i, mode="pair0")
                 for i, s in enumerate(states[:8])]
    pair_max = max((abs(x) for r in pair_rows
                    for x in r["xi_win_nonsel"] + [r["xi_win_selector"]]),
                   default=0.0)

    print("null 1 — ablation-env calibration (independent seeds)...")
    abl_pool = collect_states(n_games=2, env_mode="aoe_ablation",
                              seed0=args.seed + 100)
    abl_states = sample_stratified(abl_pool, 12, rng)
    abl_rows = [xi_for_state(s, args.K, crn=500 + i, mode="abl0")
                for i, s in enumerate(abl_states)]
    abl_sum = _summarize(abl_rows)

    est_sum = _summarize(rows)
    out = {
        "protocol": "A3 smoke — estimator validation only, not a result",
        "K": args.K, "seed": args.seed,
        "estimator": est_sum,
        "null_pairing_max_abs": pair_max,
        "null_pairing_pass": pair_max == 0.0,
        "null_ablation": abl_sum,
        "null_ablation_pass": (abl_sum["median_xi_win"] is not None and
                               abs(abl_sum["mean_xi_win"]) <
                               2 * max(abl_sum["se_xi_win"], 1e-9)),
        "rows": rows, "null_ablation_rows": abl_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    path = os.path.join(args.out_dir,
                        f"xi_smoke_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n== Ξ smoke summary (win-share scale, non-selectors) ==")
    print(f"  states={est_sum['n_states']}  median Ξ̂={est_sum['median_xi_win']:+.4f}"
          f"  mean={est_sum['mean_xi_win']:+.4f} (SE {est_sum['se_xi_win']:.4f})"
          f"  frac>0={est_sum['frac_positive_win']:.2f}")
    print(f"  by role: { {k: round(v, 4) for k, v in est_sum['median_xi_win_by_role'].items()} }")
    print(f"  null pairing: max|Ξ̂|={pair_max:.6f} → "
          f"{'PASS' if out['null_pairing_pass'] else 'FAIL'}")
    print(f"  null ablation: mean={abl_sum['mean_xi_win']:+.4f} "
          f"(SE {abl_sum['se_xi_win']:.4f}) → "
          f"{'PASS' if out['null_ablation_pass'] else 'FAIL'}")
    print(f"  elapsed {out['elapsed_s']}s → {path}")


if __name__ == "__main__":
    main()
