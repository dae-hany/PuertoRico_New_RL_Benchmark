"""
Pinning tests for three officially-clarified rules (rule/RULE_CLARIFICATIONS.md).

History: an automated engine audit (2026-08-05) flagged all three as
deviations and the engine was briefly "fixed" the wrong way; the first author
challenged it and the official rulebook settled it — the ORIGINAL engine
behavior was correct on all three. These tests pin the official behavior so
no future audit or refactor regresses it without tripping.

R1 — Captain: among legal ships the player MUST take the max-loading one
     (free choice applies to the KIND of good, not the ship).
R2 — VP chips: players keep earning full VP after the chip supply empties
     ("track them with pencil and paper"); depletion only triggers game end.
R3 — Hospice/University: colonist falls back supply → colonist ship → none.
"""

import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.constants import BuildingType, Good, Phase, TileType
from env.engine import PuertoRicoGame
from env.pr_env import PuertoRicoEnv


def _fresh_game(seed=0):
    g = PuertoRicoGame(3, rng=random.Random(seed))
    g.start_game()
    return g


def _force_phase(g, phase, player=0):
    g.current_phase = phase
    g.current_player_idx = player


def _quiet_captain_state(g, player=0):
    """Enter Captain phase with the privilege bonus neutralized."""
    _force_phase(g, Phase.CAPTAIN, player)
    g._captain_privilege_used = True
    g.active_role_player = (player + 1) % 3  # acting player has no privilege


# ── R1: forced max-loading ship ──────────────────────────────────────────────

def test_captain_must_choose_max_loading_ship():
    g = _fresh_game()
    _quiet_captain_state(g)
    p = g.players[0]
    p.goods[Good.CORN] = 5
    caps = [s.capacity for s in g.cargo_ships]  # 3P: 4/5/6, all empty

    # smaller ship would strand a barrel → official rules forbid it
    with pytest.raises(ValueError, match="maximizes"):
        g.action_captain_load(0, 0, Good.CORN)  # cap 4 < loadable 5

    # the max-loading ship is legal and loads the mandatory maximum
    g.action_captain_load(0, 2, Good.CORN)      # cap 6 → loads all 5
    assert g.cargo_ships[2].current_load == 5
    assert g.cargo_ships[2].good_type == Good.CORN
    assert p.goods[Good.CORN] == 0
    assert caps == [4, 5, 6]


def test_captain_mask_marks_only_max_loading_ships_but_all_kinds():
    env = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    env.reset(seed=3)
    g = env.game
    _quiet_captain_state(g)
    p = g.players[0]
    for good in Good:
        p.goods[good] = 0
    # 5 corn: the 4-ship strands a barrel (loads 4) while the 5- and 6-ships
    # both take all 5 — max-loading ships tie, so exactly those two are legal.
    # 1 indigo: every empty ship takes it fully → kind stays freely selectable.
    p.goods[Good.CORN] = 5
    p.goods[Good.INDIGO] = 1

    mask = env.valid_action_mask()
    corn = [bool(mask[44 + ship * 5 + Good.CORN.value]) for ship in range(3)]
    assert corn == [False, True, True], "only max-loading ships (ties allowed) are selectable"
    # KIND choice stays free: indigo actions must also be available
    indigo = [bool(mask[44 + ship * 5 + Good.INDIGO.value]) for ship in range(3)]
    assert any(indigo), "the player need not pick the kind that loads the most"


# ── R2: VP payments continue past chip exhaustion ────────────────────────────

def test_vp_payment_continues_when_chips_run_out():
    g = _fresh_game()
    _quiet_captain_state(g)
    p = g.players[0]
    p.goods[Good.CORN] = 4
    g.vp_chips = 2
    vp_before = p.vp_chips

    g.action_captain_load(0, 2, Good.CORN)  # loads 4 with only 2 chips left
    assert p.vp_chips == vp_before + 4, "full VP despite chip shortage (pencil & paper)"
    # Negative supply persists as the armed game-end trigger; check_game_end
    # evaluates it at round end (vp_chips <= 0), not mid-phase.
    assert g.vp_chips == -2, "negative supply = game-end trigger, not a cap"


# ── R3: colonist fallback supply → ship → none ──────────────────────────────

def _occupy_building(p, b_type):
    p.build_building(b_type)
    for b in p.city_board:
        if b.building_type == b_type:
            b.colonists = 1
            return
    raise AssertionError("building not placed")


def test_hospice_falls_back_to_colonist_ship():
    g = _fresh_game()
    p = g.players[0]
    p.doubloons = 20
    _occupy_building(p, BuildingType.HOSPICE)
    g.face_up_plantations = [TileType.CORN_PLANTATION, TileType.CORN_PLANTATION]

    # supply empty, ship stocked → take from the ship
    g.colonists_supply = 0
    g.colonists_ship = 3
    _force_phase(g, Phase.SETTLER, 0)
    g.action_settler(0, tile_choice=0)
    assert p.island_board[-1].is_occupied
    assert g.colonists_ship == 2

    # supply and ship both empty → the player takes none
    g.colonists_supply = 0
    g.colonists_ship = 0
    _force_phase(g, Phase.SETTLER, 0)
    g.action_settler(0, tile_choice=0)
    assert not p.island_board[-1].is_occupied


def test_university_falls_back_to_colonist_ship():
    g = _fresh_game()
    p = g.players[0]
    p.doubloons = 20
    _occupy_building(p, BuildingType.UNIVERSITY)
    g.colonists_supply = 0
    g.colonists_ship = 3
    _force_phase(g, Phase.BUILDER, 0)

    g.action_builder(0, building_choice=BuildingType.SMALL_MARKET)
    built = [b for b in p.city_board if b.building_type == BuildingType.SMALL_MARKET]
    assert len(built) == 1
    assert built[0].colonists == 1, "colonist must come from the ship when supply is empty"
    assert g.colonists_ship == 2


def test_university_colonist_lands_on_the_new_large_building():
    """
    Rulebook (extracted:970-973): the University places the colonist "on the
    newly acquired tile". A large building occupies two city spaces and is
    stored as (building, OCCUPIED_SPACE), so targeting city_board[-1] put the
    colonist on the dummy space and left the large building unoccupied —
    silently forfeiting its bonus VP. Found in the 2026-08-07 rules audit.
    """
    from env.engine import PuertoRicoGame
    from configs.constants import BuildingType, Phase

    g = PuertoRicoGame(3)
    p = g.players[0]
    p.build_building(BuildingType.UNIVERSITY)
    next(b for b in p.city_board
         if b.building_type == BuildingType.UNIVERSITY).colonists = 1
    assert p.is_building_occupied(BuildingType.UNIVERSITY)

    p.doubloons = 20
    g.current_phase = Phase.BUILDER
    g.current_player_idx = 0
    g.active_role_player = 0
    supply_before = g.colonists_supply
    g.action_builder(0, BuildingType.FORTRESS)

    fortress = next(b for b in p.city_board
                    if b.building_type == BuildingType.FORTRESS)
    dummy = [b for b in p.city_board
             if b.building_type == BuildingType.OCCUPIED_SPACE]
    assert fortress.colonists == 1, "colonist must land on the large building"
    assert all(d.colonists == 0 for d in dummy), "dummy space must stay empty"
    assert p.is_building_occupied(BuildingType.FORTRESS)
    assert g.colonists_supply == supply_before - 1
