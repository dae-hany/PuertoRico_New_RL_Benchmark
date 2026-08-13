"""
Regression test for the Mayor-phase deadlock (found 2026-08-05 by the
mask-engine assert, during rerun row abl_sp_full_s4 at ~311k steps).

Failure mode: the Mayor phase is the only phase without a pass action, so its
action mask legitimately empties when a player still holds colonists but every
island tile and city slot is filled. `_execute_auto_actions` returned False on
an empty mask BEFORE reaching its Mayor auto-advance branch, so the phase
deadlocked: `observe()` handed out an all-zero mask, and an agent selecting
argmax over all -inf logits produced action 0 (a role pick) that the engine
rejected — surfacing as an AssertionError from the mask-engine invariant.

Rare under random play (0 hits in 240 random games) because it needs a filled
board; trained policies build enough to reach it.
"""

import os
import random
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.constants import BuildingType, Phase, Role, TileType
from env.pr_env import PuertoRicoEnv
from env.aoe_ablation_env import AOEAblationEnv


def _fill_board_completely(p):
    """Occupy every island tile and fill every city slot."""
    for t in p.island_board:
        if t.tile_type == TileType.EMPTY:
            t.tile_type = TileType.CORN_PLANTATION
        t.is_occupied = True
    for b in p.city_board:
        if b.building_type in (BuildingType.EMPTY, BuildingType.OCCUPIED_SPACE):
            b.building_type = BuildingType.SMALL_MARKET
        from configs.constants import BUILDING_DATA
        b.colonists = BUILDING_DATA[b.building_type][2]


def test_ablation_mayor_with_empty_colonist_ship_does_not_deadlock():
    """The reachable path that actually crashed rerun row abl_sp_full_s4.

    Official rule (rule/RULE_CLARIFICATIONS.md source text): "When the
    colonist supply runs out, the mayor may not use this privilege and, of
    course, does not refill the colonist ship." So late in a game the ship can
    be empty; in the ablation engine only the selector draws from it, so the
    selector enters its Mayor phase holding zero colonists and the mask is
    legitimately empty. No board manipulation is needed — plain engine calls
    reach this state.
    """
    env = AOEAblationEnv(num_players=3, random_seed_mode=True)
    env.reset(seed=5)
    g = env.game
    g.colonists_ship = 0
    g.colonists_supply = 0

    sel = g.current_player_idx
    before = g.players[sel].unplaced_colonists
    g.select_role(sel, Role.MAYOR)

    assert g.current_phase == Phase.MAYOR
    assert g.players[sel].unplaced_colonists == before == 0, "selector draws nothing"
    assert not env.valid_action_mask().any(), "precondition: mask legitimately empty"

    # Must not stall: the auto-action layer advances instead of returning False.
    assert env._execute_auto_actions() is True
    assert g.current_phase != Phase.MAYOR or g.current_player_idx != sel


@pytest.mark.parametrize("EnvCls", [PuertoRicoEnv, AOEAblationEnv])
def test_mayor_phase_with_no_placeable_slot_does_not_deadlock(EnvCls):
    env = EnvCls(num_players=3, random_seed_mode=True)
    env.reset(seed=17)
    g = env.game

    idx = g.current_player_idx
    p = g.players[idx]
    g.current_phase = Phase.MAYOR
    _fill_board_completely(p)
    p.unplaced_colonists = 2  # colonists in hand, nowhere to put them

    assert not env.valid_action_mask().any(), "precondition: mask is legitimately empty"

    # The auto-action layer must advance the turn rather than stall.
    assert env._execute_auto_actions() is True
    advanced = (g.current_player_idx != idx) or (g.current_phase != Phase.MAYOR)
    assert advanced, "Mayor phase must move on when the player cannot place"


@pytest.mark.parametrize("EnvCls", [PuertoRicoEnv, AOEAblationEnv])
def test_agent_never_faces_an_all_zero_mask_on_its_turn(EnvCls):
    """End-to-end: play games with boards forced full mid-game; the acting
    agent must always have at least one legal action."""
    rng = np.random.default_rng(3)
    env = EnvCls(num_players=3, random_seed_mode=True)

    for game_i in range(6):
        env.reset(seed=200 + game_i)
        forced = False
        steps = 0
        while env.agents and steps < 3000:
            a = env.agent_selection
            if env.terminations.get(a, False) or env.truncations.get(a, False):
                env.step(None)
                continue
            # Once per game, fill the acting player's board to manufacture the
            # deadlock precondition for the upcoming Mayor phases. Then let the
            # auto-action layer settle, exactly as the tail of step() does —
            # otherwise the assertion inspects a state no real turn ever sees.
            if not forced and steps > 40:
                _fill_board_completely(env.game.players[env.game.current_player_idx])
                forced = True
                while env.agents and env._execute_auto_actions():
                    if env.game.check_game_end():
                        break
                env.agent_selection = f"player_{env.game.current_player_idx}"
                continue
            obs = env.observe(a)
            mask = obs["action_mask"]
            assert mask.sum() > 0, (
                f"all-zero mask on {a}'s turn in phase "
                f"{env.game.current_phase} (game {game_i}, step {steps})")
            env.step(int(rng.choice(np.where(mask)[0])))
            steps += 1
