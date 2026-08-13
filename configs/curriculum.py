"""
Curriculum stage configurations (WS2 — Curriculum x AOE factorial).

Each stage restricts which goods and buildings exist in the game via the
engine's supply-override `game_config`, while observation (293) and action
(200) spaces stay fixed — the legality mask does the restriction. Crossed
with the AOE on/off axis (env_mode standard vs aoe_ablation) this yields the
factorial design that separates "the game is simpler" from "AOE is absent"
(reviewer 3's alternative hypothesis).

Ladder (advisor 2026-08-04): Stage 1 production-only / 3 goods →
Stage 2 + violet buildings → Stage 3 full game. Reviewer 3's "fewer ships"
element is deliberately NOT adopted: ship slots are structural in the
encoding, and the goods reduction already renders the extra ships
economically inert.

All stages keep CORN and INDIGO (initial player plantations) — enforced by
the engine.
"""

from configs.constants import Good, BuildingType

_GOODS_3 = frozenset({Good.CORN, Good.SUGAR, Good.INDIGO})

_PRODUCTION_3GOODS = frozenset({
    BuildingType.SMALL_INDIGO_PLANT,
    BuildingType.SMALL_SUGAR_MILL,
    BuildingType.INDIGO_PLANT,
    BuildingType.SUGAR_MILL,
})

_VIOLETS = frozenset(
    b for b in BuildingType
    if BuildingType.SMALL_MARKET <= b <= BuildingType.CITY_HALL
)

STAGE_CONFIGS = {
    1: {"allowed_goods": _GOODS_3, "allowed_buildings": _PRODUCTION_3GOODS},
    2: {"allowed_goods": _GOODS_3, "allowed_buildings": _PRODUCTION_3GOODS | _VIOLETS},
    3: None,  # full game
}


def get_stage_config(stage: int):
    """Stage 0 or 3 → None (full game); stages 1-2 → supply-override dict."""
    if stage in (0, 3):
        return None
    if stage not in STAGE_CONFIGS:
        raise ValueError(f"Unknown curriculum stage {stage}; use 0-3")
    return STAGE_CONFIGS[stage]
