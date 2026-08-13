"""
Within-Phase AOE-Ablation Puerto Rico Game Engine.

In this variant, only the player who selected a role performs that role's
phase action; non-selectors receive NO action opportunity during the phase.
This forces the non-selectors' granted-action gain to zero, collapsing the
within-phase AOE term Ξ_i to zero — and nothing more.  The game remains a
coupled multi-player game: role exclusion within the round, shared resource
scarcity (buildings, plantations, goods, colonists, ships), and the common
game-ending conditions all still tie the players' fates together (cf. main
paper §IV).  It is a counterfactual control environment for the within-phase
opportunity-sharing channel, not a decomposition into single-agent MDPs.

Key differences from the standard engine (PuertoRicoGame):
  • _advance_phase_turn(): ends the phase immediately after the selector acts
  • select_role() for Craftsman: only the selector produces goods
  • select_role() for Mayor: only the selector receives colonists from the ship
  • _execute_phase_cleanup() for Mayor: refill colonist ship based on
    the selector's building empty slots only (not all players')
  • Colonist ship initial size is 1 (only one player will draw from it)
  • Captain Store: only the selector stores/discards goods
"""

import random
from typing import Optional

from configs.constants import (
    Phase, Role, Good, TileType, BuildingType,
    BUILDING_DATA, COLONIST_SUPPLY_SETUP,
)
from env.engine import PuertoRicoGame


class AOEAblationGame(PuertoRicoGame):
    """Puerto Rico engine with AOE completely ablated (selector-only phases)."""

    def __init__(self, num_players: int, doubloon_per_round: int = 1, rng=None,
                 game_config=None):
        super().__init__(num_players, doubloon_per_round, rng=rng,
                         game_config=game_config)
        # Override: colonist ship starts at 1 (only 1 player will draw)
        self.colonists_ship = 1

    # ──────────────────────────────────────────────────────────────────────────
    # Phase turn advancement — selector only
    # ──────────────────────────────────────────────────────────────────────────

    def _advance_phase_turn(self):
        """
        AOE-Ablation override: after the selector finishes, end the phase
        immediately (no cycling to other players).
        """
        if self.current_phase == Phase.CAPTAIN:
            # Captain: the selector keeps shipping until they pass
            if self.current_player_idx in self._captain_passed_players:
                # Move to Captain Store for the selector only
                self.current_phase = Phase.CAPTAIN_STORE
                self.players_taken_action = 0
                self.current_player_idx = self.active_role_player_idx()
                self._storage_assignments = {
                    i: {'windrose': None, 'warehouses': []}
                    for i in range(self.num_players)
                }
            # else: selector continues their shipping turns

        elif self.current_phase == Phase.CAPTAIN_STORE:
            # Selector finishes storing/discarding → end phase
            self.players_taken_action += 1
            self._execute_phase_cleanup()
            self._end_phase()

        elif self.current_phase == Phase.MAYOR:
            # Selector finishes colonist placement → end phase
            self.players_taken_action += 1
            self._execute_phase_cleanup()
            self._end_phase()

        else:
            # Settler, Builder, Trader: selector acts once → end phase
            self.players_taken_action += 1
            self._hacienda_used = False
            self._execute_phase_cleanup()
            self._end_phase()

    # ──────────────────────────────────────────────────────────────────────────
    # Role selection — override Craftsman and Mayor
    # ──────────────────────────────────────────────────────────────────────────

    def select_role(self, player_idx: int, role: Role):
        """
        AOE-Ablation override for role selection.

        Most roles use the parent logic unchanged because _advance_phase_turn
        already ensures non-selectors never get a turn.  Craftsman and Mayor
        require special handling because the parent select_role() performs
        "all-player" logic inline.
        """
        if player_idx != self.current_player_idx:
            raise ValueError("Not this player's turn to pick a role!")
        if role not in self.available_roles:
            raise ValueError("Role not available!")

        p = self.players[player_idx]

        # Give accumulated doubloons for this role
        earned_doubloons = self.role_doubloons[role]
        if earned_doubloons > 0:
            p.add_doubloons(earned_doubloons)
            self.role_doubloons[role] = 0

        self.available_roles.remove(role)
        self.roles_in_play.append(role)
        self.active_role = role

        self.active_role_player = player_idx
        self.players_taken_action = 0
        self.current_player_idx = player_idx

        # ── Craftsman: selector-only production ──────────────────────────
        if role == Role.CRAFTSMAN:
            self.current_phase = Phase.CRAFTSMAN
            self._execute_craftsman_production_selector_only()

            can_privilege = any(
                self.goods_supply[g] > 0
                for g in getattr(self, '_craftsman_produced_kinds', [])
            )
            if can_privilege:
                self.current_player_idx = self.active_role_player_idx()
            else:
                self._end_phase()

        # ── Mayor: selector-only colonist distribution ──────────────────
        elif role == Role.MAYOR:
            self.current_phase = Phase.MAYOR

            # Privilege: take 1 from supply
            if self.colonists_supply > 0:
                p.unplaced_colonists += 1
                self.colonists_supply -= 1

            # All colonists on the ship go to the selector only
            while self.colonists_ship > 0:
                p.unplaced_colonists += 1
                self.colonists_ship -= 1

            # Recall all colonists for placement
            p.recall_all_colonists()

        # ── All other roles: parent logic is fine (phase turn handles skipping) ──
        elif role == Role.SETTLER:
            self.current_phase = Phase.SETTLER
        elif role == Role.BUILDER:
            self.current_phase = Phase.BUILDER
        elif role == Role.TRADER:
            self.current_phase = Phase.TRADER
        elif role == Role.CAPTAIN:
            self.current_phase = Phase.CAPTAIN
            self._captain_passed_players = set()
            self._wharf_used = {i: False for i in range(self.num_players)}
        elif role in (Role.PROSPECTOR_1, Role.PROSPECTOR_2):
            self.current_phase = Phase.PROSPECTOR
            p.add_doubloons(1)
            self._end_phase()

    # ──────────────────────────────────────────────────────────────────────────
    # Craftsman: selector-only production
    # ──────────────────────────────────────────────────────────────────────────

    def _execute_craftsman_production_selector_only(self):
        """Produce goods for the selector only (non-selectors get nothing)."""
        self._craftsman_produced_kinds = []

        idx = self.active_role_player_idx()
        p = self.players[idx]

        production = {g: 0 for g in Good}
        corn_plantations = sum(
            1 for t in p.island_board
            if t.tile_type == TileType.CORN_PLANTATION and t.is_occupied
        )
        production[Good.CORN] = corn_plantations

        raw_indigo = sum(1 for t in p.island_board if t.tile_type == TileType.INDIGO_PLANTATION and t.is_occupied)
        raw_sugar = sum(1 for t in p.island_board if t.tile_type == TileType.SUGAR_PLANTATION and t.is_occupied)
        raw_tobacco = sum(1 for t in p.island_board if t.tile_type == TileType.TOBACCO_PLANTATION and t.is_occupied)
        raw_coffee = sum(1 for t in p.island_board if t.tile_type == TileType.COFFEE_PLANTATION and t.is_occupied)

        cap_indigo = sum(b.colonists for b in p.city_board if b.building_type in (BuildingType.SMALL_INDIGO_PLANT, BuildingType.INDIGO_PLANT))
        cap_sugar = sum(b.colonists for b in p.city_board if b.building_type in (BuildingType.SMALL_SUGAR_MILL, BuildingType.SUGAR_MILL))
        cap_tobacco = sum(b.colonists for b in p.city_board if b.building_type == BuildingType.TOBACCO_STORAGE)
        cap_coffee = sum(b.colonists for b in p.city_board if b.building_type == BuildingType.COFFEE_ROASTER)

        production[Good.INDIGO] = min(raw_indigo, cap_indigo)
        production[Good.SUGAR] = min(raw_sugar, cap_sugar)
        production[Good.TOBACCO] = min(raw_tobacco, cap_tobacco)
        production[Good.COFFEE] = min(raw_coffee, cap_coffee)

        kinds_produced = []
        for g in Good:
            if production[g] > self.goods_supply[g]:
                self.contention_blocked_production += (production[g] - self.goods_supply[g])

            amount = min(production[g], self.goods_supply[g])
            if amount > 0:
                p.add_good(g, amount)
                self.goods_supply[g] -= amount
                kinds_produced.append(g)

        if p.is_building_occupied(BuildingType.FACTORY):
            kp = len(kinds_produced)
            if kp == 2: p.add_doubloons(1)
            elif kp == 3: p.add_doubloons(2)
            elif kp == 4: p.add_doubloons(3)
            elif kp == 5: p.add_doubloons(5)

        self._craftsman_produced_kinds = kinds_produced

    # ──────────────────────────────────────────────────────────────────────────
    # Phase cleanup — override Mayor colonist ship refill
    # ──────────────────────────────────────────────────────────────────────────

    def _execute_phase_cleanup(self):
        """
        AOE-Ablation override: Mayor phase refill is based on the selector's
        building empty slots only (not all players').
        """
        if self.current_phase == Phase.MAYOR:
            # Compute building capacity for the SELECTOR only
            selector_idx = self.active_role_player_idx()
            selector = self.players[selector_idx]

            capacity = 0
            for b in selector.city_board:
                capacity += BUILDING_DATA[b.building_type][2] - b.colonists

            # Minimum 1 colonist on ship (only 1 player draws from it)
            refill = max(capacity, 1)
            if refill > self.colonists_supply:
                self._colonists_ship_underfilled = True

            actual_refill = min(refill, self.colonists_supply)
            self.colonists_ship = actual_refill
            self.colonists_supply -= actual_refill

        elif self.current_phase == Phase.CAPTAIN_STORE:
            # Empty full ships (same as parent)
            for ship in self.cargo_ships:
                if ship.is_full:
                    if ship.good_type is not None:
                        self.goods_supply[ship.good_type] += ship.current_load
                    ship.current_load = 0
                    ship.good_type = None
            # Reset captain privilege
            self._captain_privilege_used = False

        elif self.current_phase == Phase.SETTLER:
            self.plantation_discard.extend(self.face_up_plantations)
            self.face_up_plantations.clear()
            self._deal_face_up_plantations()

        elif self.current_phase == Phase.TRADER:
            if len(self.trading_house) == 4:
                for good in self.trading_house:
                    self.goods_supply[good] += 1
                self.trading_house.clear()
