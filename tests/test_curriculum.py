"""
Unit tests for the WS2 curriculum supply-override (Curriculum x AOE factorial).

The override must restrict which goods/buildings EXIST without changing the
observation (293) or action (200) spaces — the legality mask does all the
restriction — and must leave the full game bit-identical when absent.
"""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.constants import Good, BuildingType, TileType
from configs.curriculum import get_stage_config, STAGE_CONFIGS
from env.pr_env import PuertoRicoEnv
from env.aoe_ablation_env import AOEAblationEnv


def test_stage_configs_are_a_ladder():
    s1, s2 = STAGE_CONFIGS[1], STAGE_CONFIGS[2]
    assert STAGE_CONFIGS[3] is None and get_stage_config(0) is None
    assert s1["allowed_goods"] == s2["allowed_goods"] == {Good.CORN, Good.SUGAR, Good.INDIGO}
    assert s1["allowed_buildings"] < s2["allowed_buildings"]
    # stage 1 is production-only; stage 2 adds every violet building
    assert BuildingType.SMALL_MARKET not in s1["allowed_buildings"]
    assert BuildingType.SMALL_MARKET in s2["allowed_buildings"]
    assert BuildingType.CITY_HALL in s2["allowed_buildings"]
    # buildings for excluded goods stay excluded at both stages
    for cfg in (s1, s2):
        assert BuildingType.COFFEE_ROASTER not in cfg["allowed_buildings"]
        assert BuildingType.TOBACCO_STORAGE not in cfg["allowed_buildings"]


def test_engine_rejects_config_without_initial_goods():
    from env.engine import PuertoRicoGame
    with pytest.raises(AssertionError):
        PuertoRicoGame(3, game_config={"allowed_goods": {Good.CORN, Good.SUGAR}})


def _random_playout_steps(env, n_steps, rng):
    episodes_done = 0
    steps = 0
    excluded_building_actions_seen = 0
    cfg = env.game_config or {}
    allowed_b = cfg.get("allowed_buildings")
    allowed_g = cfg.get("allowed_goods")

    while steps < n_steps:
        a = env.agent_selection
        if env.terminations.get(a, False) or env.truncations.get(a, False):
            env.step(None)
            if not env.agents:
                episodes_done += 1
                env.reset()
            continue
        mask = env.valid_action_mask()
        if allowed_b is not None:
            for b in BuildingType:
                if b in (BuildingType.EMPTY, BuildingType.OCCUPIED_SPACE):
                    continue
                if b not in allowed_b:
                    assert not mask[16 + b.value], f"mask allows excluded building {b.name}"
        if allowed_g is not None:
            for g in Good:
                if g not in allowed_g:
                    assert env.game.goods_supply[g] == 0
                    for p in env.game.players:
                        assert p.goods[g] == 0, f"player holds excluded good {g.name}"
        valid = np.where(mask)[0]
        assert len(valid) > 0
        env.step(int(rng.choice(valid)))
        steps += 1
    return episodes_done


def test_stage1_playout_respects_restrictions_and_terminates():
    rng = np.random.default_rng(21)
    env = PuertoRicoEnv(num_players=3, random_seed_mode=True,
                        game_config=get_stage_config(1))
    env.reset(seed=100)
    episodes = _random_playout_steps(env, 900, rng)
    assert episodes >= 1, "stage-1 games must still reach a game-end condition"
    # plantation deck never contained excluded types
    for t in env.game.plantation_stack + env.game.plantation_discard + env.game.face_up_plantations:
        assert t in (TileType.CORN_PLANTATION, TileType.SUGAR_PLANTATION,
                     TileType.INDIGO_PLANTATION, TileType.EMPTY)


def test_stage2_playout_in_ablation_env():
    rng = np.random.default_rng(22)
    env = AOEAblationEnv(num_players=3, random_seed_mode=True,
                         game_config=get_stage_config(2))
    env.reset(seed=101)
    episodes = _random_playout_steps(env, 700, rng)
    assert episodes >= 1


def test_no_config_is_identical_to_full_game():
    fp = []
    for cfg in (None, get_stage_config(3), get_stage_config(0)):
        env = PuertoRicoEnv(num_players=3, random_seed_mode=True, game_config=cfg)
        env.reset(seed=55)
        g = env.game
        fp.append((g.governor_idx, tuple(g.plantation_stack),
                   tuple(sorted((b.value, c) for b, c in g.building_supply.items())),
                   tuple(sorted((k.value, v) for k, v in g.goods_supply.items()))))
    assert fp[0] == fp[1] == fp[2]


def test_obs_and_action_spaces_unchanged_under_curriculum():
    from env.wrappers import CleanRLAECWrapper
    env = CleanRLAECWrapper(PuertoRicoEnv(num_players=3, random_seed_mode=True,
                                          game_config=get_stage_config(1)))
    env.reset(seed=7)
    obs = env.observe("player_1")
    assert obs["observation"].shape == (293,)
    assert obs["action_mask"].shape == (200,)
