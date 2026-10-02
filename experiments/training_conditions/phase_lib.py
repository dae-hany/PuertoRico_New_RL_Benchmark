"""Single-phase branches and continuation rollouts with stored outcomes (E2, E4).

Policy construction and action selection are reused from the archived
xi_measure.py, so that reference policies behave as in the archived
measurements: PPO acts greedily; epsilon-AVA and MCTS carry private seeded
random number generators.
"""
from __future__ import annotations

import copy
import hashlib
import json

import common  # noqa: F401
from common import N_PLAYERS, default_lowest, default_preserving, occupancy

import numpy as np

import xi_measure as X
from configs.constants import Phase
from env.aoe_ablation_engine import AOEAblationGame

BRANCHES = ("S", "A", "D1", "D0")
STEP_LIMIT = 20000


def archived_checkpoint(arm: str, seed: int) -> str:
    return f"results/rerun_20260804/{arm}_sp_full_s{seed}/checkpoints/ckpt_final.pt"


def reference_token(name: str) -> str:
    """'ava_eps', 'ppo_std_s<k>' (archived standard policy) or 'ppo_new_s<k>'
    (new standard policy) -> policy token understood by xi_measure."""
    if name == "ava_eps":
        return "ava_eps"
    if name.startswith("ppo_std_s"):
        return "ppo:" + archived_checkpoint("std", int(name[-1]))
    if name.startswith("ppo_new_s"):
        return ("ppo:results/training_conditions/train/"
                f"standard_s{int(name[-1])}/checkpoints/ckpt_final.pt")
    raise ValueError(name)


def state_digest(game) -> str:
    """SHA-256 of a canonical serialization of the engine state.

    The within-phase turn counter (players_taken_action) is omitted: it is
    reset at every role selection and carries no information between phases.
    """
    value = {
        "round": game.round_number, "governor": game.governor_idx,
        "current": game.current_player_idx,
        "phase": None if game.current_phase is None else int(game.current_phase),
        "active_role": None if game.active_role is None else int(game.active_role),
        "active_role_player": game.active_role_player,
        "vp_chips": game.vp_chips, "colonists_supply": game.colonists_supply,
        "colonists_ship": game.colonists_ship,
        "goods_supply": {int(k): v for k, v in game.goods_supply.items()},
        "ships": [[s.capacity, s.current_load,
                   None if s.good_type is None else int(s.good_type)]
                  for s in game.cargo_ships],
        "trading_house": [int(g) for g in game.trading_house],
        "quarry_stack": game.quarry_stack,
        "plantation_stack": [int(t) for t in game.plantation_stack],
        "face_up": [int(t) for t in game.face_up_plantations],
        "discard": [int(t) for t in game.plantation_discard],
        "building_supply": {int(k): v for k, v in game.building_supply.items()},
        "available_roles": [int(r) for r in game.available_roles],
        "roles_in_play": [int(r) for r in game.roles_in_play],
        "role_doubloons": {int(k): v for k, v in game.role_doubloons.items()},
        "flags": [bool(game._captain_privilege_used),
                  {int(k): bool(v) for k, v in game._wharf_used.items()},
                  sorted(int(i) for i in game._captain_passed_players),
                  bool(game._hacienda_used),
                  bool(game._colonists_ship_underfilled)],
        "players": [{
            "doubloons": p.doubloons, "vp_chips": p.vp_chips,
            "unplaced": p.unplaced_colonists,
            "goods": {int(k): v for k, v in p.goods.items()},
            "island": [[int(t.tile_type), bool(t.is_occupied)] for t in p.island_board],
            "city": [[int(b.building_type), b.colonists] for b in p.city_board],
            "goods_produced": p.goods_produced,
            "doubloons_earned": p.doubloons_earned,
        } for p in game.players],
    }
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def run_phase(env, seed: int, selector: int, nonselector_mode: str, previous):
    """Execute the selected role's phase. nonselector_mode: policy | d1 | d0.

    Returns (env, nonselector decisions, exposed decisions in the phase).
    The selector follows the reference policy in every mode.
    """
    agents = {i: (X.make_proxy(seed * 10 + i) if i == selector
                  else X.make_harvester(seed * 10 + i))
              for i in range(N_PLAYERS)}
    game = env.unwrapped.game
    nonselector, steps = 0, 0
    while env.agents and game.current_phase != Phase.END_ROUND:
        X._skip_dead(env)
        if not env.agents:
            break
        who = env.unwrapped.agent_name_mapping[env.agent_selection]
        if who != selector:
            nonselector += 1
        if who != selector and nonselector_mode != "policy":
            mask = env.observe(env.agent_selection)["action_mask"]
            if nonselector_mode == "d1":
                action = default_preserving(mask, game, who, previous)
            else:
                action = default_lowest(mask)
        else:
            action = X._proxy_action(env, agents[who])
        env.step(action)
        steps += 1
        game = env.unwrapped.game
        if steps >= STEP_LIMIT:
            raise RuntimeError("phase exceeded the decision limit")
    return env, nonselector, steps


def rollouts(env, K: int, seed_base: int) -> list:
    """K continuations under the reference policy; returns final (VP, tie-breaker)
    for every player in every rollout, or None for a rollout that reached the
    decision limit."""
    out = []
    for k in range(K):
        sim = copy.deepcopy(env)
        X._determinize(sim, seed_base + k)
        agents = {i: X.make_proxy((seed_base + k) * 10 + i) for i in range(N_PLAYERS)}
        steps = 0
        while sim.agents:
            X._skip_dead(sim)
            if not sim.agents:
                break
            who = sim.unwrapped.agent_name_mapping[sim.agent_selection]
            sim.step(X._proxy_action(sim, agents[who]))
            steps += 1
            if steps >= STEP_LIMIT:
                break
        if sim.agents:
            out.append(None)
        else:
            out.append([[int(s[0]), int(s[1])] for s in sim.unwrapped.game.get_scores()])
    return out


def branch_outcomes(snapshot, role_action: int, selector: int, branch: str,
                    seed: int, K: int) -> dict:
    """One branch from a saved pre-selection state: phase once, then K rollouts."""
    env = copy.deepcopy(snapshot)
    game = env.unwrapped.game
    previous = occupancy(game)
    original = type(game)
    if branch == "A":
        game.__class__ = AOEAblationGame
    X._determinize(env, seed)
    env.step(role_action)
    mode = {"S": "policy", "A": "policy", "D1": "d1", "D0": "d0"}[branch]
    env, nonselector, steps = run_phase(env, seed, selector, mode, previous)
    if branch == "A":
        assert nonselector == 0, "a nonselector acted in the selector-only branch"
        env.unwrapped.game.__class__ = original
    return {"nonselector_decisions": nonselector, "phase_decisions": steps,
            "post_phase_digest": state_digest(env.unwrapped.game),
            "scores": rollouts(env, K, seed * 1000)}
