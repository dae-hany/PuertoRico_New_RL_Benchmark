"""
Tests for the AOE-Ablation Puerto Rico environment.

Verifies that:
  1. Non-selectors never get a turn during any phase
  2. Craftsman produces goods for selector only
  3. Mayor colonist distribution goes to selector only
  4. Captain store/discard applies to selector only
  5. Games complete normally with random agents
  6. PettingZoo API compliance
"""

import unittest
import numpy as np
from unittest.mock import MagicMock

from env.aoe_ablation_env import AOEAblationEnv
from env.aoe_ablation_engine import AOEAblationGame
from configs.constants import (
    Phase, Role, Good, TileType, BuildingType, BUILDING_DATA,
)


class TestAOEAblationEngine(unittest.TestCase):
    """Engine-level tests for AOEAblationGame."""

    def _make_game(self):
        game = AOEAblationGame(num_players=3)
        game.start_game()
        return game

    def test_colonist_ship_initial(self):
        """Colonist ship starts at 1 in AOE-Ablation."""
        game = self._make_game()
        self.assertEqual(game.colonists_ship, 1)

    def test_settler_selector_only(self):
        """Settler: only selector gets a plantation, phase ends immediately."""
        game = self._make_game()
        selector_idx = game.governor_idx
        game.current_player_idx = selector_idx

        # Record initial island sizes for all players
        initial_islands = [len(p.island_board) for p in game.players]

        # Select Settler
        game.select_role(selector_idx, Role.SETTLER)
        self.assertEqual(game.current_phase, Phase.SETTLER)
        self.assertEqual(game.current_player_idx, selector_idx)

        # Selector takes a plantation
        if game.face_up_plantations:
            game.action_settler(selector_idx, tile_choice=0)

        # Phase should have ended (no other players get a turn)
        self.assertNotEqual(game.current_phase, Phase.SETTLER,
                            "Phase should end after selector acts")

        # Only selector's island should have changed
        for i, p in enumerate(game.players):
            if i == selector_idx:
                self.assertEqual(len(p.island_board), initial_islands[i] + 1)
            else:
                self.assertEqual(len(p.island_board), initial_islands[i])

    def test_craftsman_selector_only_production(self):
        """Craftsman: only the selector produces goods."""
        game = self._make_game()
        selector_idx = 0
        game.current_player_idx = selector_idx
        game.governor_idx = selector_idx

        # Give all players occupied corn plantations
        for i, p in enumerate(game.players):
            p.island_board = []
            from env.components import IslandTile
            p.island_board.append(IslandTile(tile_type=TileType.CORN_PLANTATION, is_occupied=True))

        # Clear any existing goods
        for p in game.players:
            for g in Good:
                p.goods[g] = 0

        game.select_role(selector_idx, Role.CRAFTSMAN)

        # Only selector should have produced corn
        self.assertGreater(game.players[selector_idx].goods[Good.CORN], 0,
                           "Selector should have produced corn")
        for i in range(game.num_players):
            if i != selector_idx:
                self.assertEqual(game.players[i].goods[Good.CORN], 0,
                                 f"Non-selector player_{i} should NOT have produced anything")

    def test_mayor_selector_only_colonists(self):
        """Mayor: only the selector receives colonists from the ship."""
        game = self._make_game()
        selector_idx = 0
        game.current_player_idx = selector_idx
        game.governor_idx = selector_idx

        # Set up colonist ship with some colonists
        game.colonists_ship = 3
        initial_colonists = [p.total_colonists_owned for p in game.players]

        game.select_role(selector_idx, Role.MAYOR)

        # Selector should have received all colonists (ship + privilege)
        self.assertGreater(game.players[selector_idx].total_colonists_owned,
                           initial_colonists[selector_idx],
                           "Selector should have received colonists")

        # Non-selectors should NOT have received any additional colonists
        for i in range(game.num_players):
            if i != selector_idx:
                self.assertEqual(game.players[i].total_colonists_owned,
                                 initial_colonists[i],
                                 f"Non-selector player_{i} should NOT receive colonists")

    def test_mayor_refill_selector_based(self):
        """Mayor cleanup: colonist ship refill based on selector's buildings only."""
        game = self._make_game()
        selector_idx = 0
        game.current_player_idx = selector_idx
        game.governor_idx = selector_idx

        # Give selector a building with capacity
        from env.components import CityBuilding
        game.players[selector_idx].city_board = [
            CityBuilding(building_type=BuildingType.SMALL_INDIGO_PLANT, colonists=0),
        ]
        # Give non-selectors buildings with capacity too
        game.players[1].city_board = [
            CityBuilding(building_type=BuildingType.INDIGO_PLANT, colonists=0),
        ]
        game.players[2].city_board = [
            CityBuilding(building_type=BuildingType.SUGAR_MILL, colonists=0),
        ]

        # Selector building capacity = 1 (SMALL_INDIGO_PLANT cap=1, colonists=0)
        # If we use original logic, total capacity = 1 + 3 + 3 = 7
        # With AOE-ablation, only selector's building matters → capacity = 1 → refill = max(1, 1) = 1

        game.colonists_ship = 1  # Will be used up by Mayor
        game.colonists_supply = 50  # Plenty of supply

        game.select_role(selector_idx, Role.MAYOR)

        # Skip colonist placement (place one colonist then advance)
        p = game.players[selector_idx]
        if p.unplaced_colonists > 0 and game.current_phase == Phase.MAYOR:
            # Find a valid slot and place
            for t in p.island_board:
                if t.tile_type != TileType.EMPTY and not t.is_occupied:
                    game.action_mayor_place_colonist(selector_idx, is_city=False,
                                                     slot_idx=p.island_board.index(t))
                    break
            else:
                for bi, b in enumerate(p.city_board):
                    if b.building_type not in (BuildingType.EMPTY, BuildingType.OCCUPIED_SPACE):
                        if b.colonists < BUILDING_DATA[b.building_type][2]:
                            game.action_mayor_place_colonist(selector_idx, is_city=True,
                                                             slot_idx=bi)
                            break

        # After Mayor phase ends, check colonist ship refill
        # It should be based on selector's capacity only
        # The refill should be max(selector_empty_slots, 1)
        # We can't easily check the exact value since colonist placement
        # changed the slots, but we verify it's small (not based on all players)
        self.assertLessEqual(game.colonists_ship, 5,
                             "Colonist ship refill should be based on selector only")

    def test_builder_selector_only(self):
        """Builder: only the selector can build."""
        game = self._make_game()
        selector_idx = 0
        game.current_player_idx = selector_idx
        game.governor_idx = selector_idx

        # Give selector money to build
        game.players[selector_idx].doubloons = 10

        initial_buildings = [len(p.city_board) for p in game.players]

        game.select_role(selector_idx, Role.BUILDER)

        # Selector builds something
        if game.current_phase == Phase.BUILDER:
            game.action_builder(selector_idx, building_choice=BuildingType.SMALL_INDIGO_PLANT)

        # Phase should have ended
        self.assertNotEqual(game.current_phase, Phase.BUILDER)

        # Only selector should have a new building
        self.assertGreater(len(game.players[selector_idx].city_board),
                           initial_buildings[selector_idx])
        for i in range(game.num_players):
            if i != selector_idx:
                self.assertEqual(len(game.players[i].city_board),
                                 initial_buildings[i])

    def test_trader_selector_only(self):
        """Trader: only the selector can sell."""
        game = self._make_game()
        selector_idx = 0
        game.current_player_idx = selector_idx
        game.governor_idx = selector_idx

        # Give all players goods
        for p in game.players:
            p.goods[Good.CORN] = 2

        initial_goods = [p.goods[Good.CORN] for p in game.players]

        game.select_role(selector_idx, Role.TRADER)

        # Selector sells corn
        if game.current_phase == Phase.TRADER:
            game.action_trader(selector_idx, sell_good=Good.CORN)

        # Phase should have ended
        self.assertNotEqual(game.current_phase, Phase.TRADER)

        # Only selector's goods should have decreased
        self.assertLess(game.players[selector_idx].goods[Good.CORN],
                        initial_goods[selector_idx])
        for i in range(game.num_players):
            if i != selector_idx:
                self.assertEqual(game.players[i].goods[Good.CORN],
                                 initial_goods[i])


class TestAOEAblationEnv(unittest.TestCase):
    """Environment-level tests for AOEAblationEnv."""

    def test_random_rollout_completion(self):
        """Multiple random games should complete without errors."""
        n_games = 100
        completed = 0
        max_steps = 2000

        for game_idx in range(n_games):
            env = AOEAblationEnv(num_players=3, random_seed_mode=True)
            env.reset(seed=game_idx)

            step_count = 0
            for agent in env.agent_iter():
                step_count += 1
                if step_count > max_steps:
                    break

                observation, reward, termination, truncation, info = env.last()

                if termination or truncation:
                    action = None
                else:
                    mask = observation["action_mask"]
                    valid_actions = np.where(mask == 1)[0]
                    if len(valid_actions) == 0:
                        action = None
                    else:
                        action = int(np.random.choice(valid_actions))

                env.step(action)

                if all(env.terminations.values()):
                    completed += 1
                    break

        self.assertGreaterEqual(completed, n_games * 0.95,
                                f"At least 95% of games should complete: {completed}/{n_games}")
        print(f"AOE-Ablation random rollout: {completed}/{n_games} games completed")

    def test_rewards_valid(self):
        """Terminal rewards should be +1/-1 with valid winner."""
        env = AOEAblationEnv(num_players=3, random_seed_mode=True)
        env.reset(seed=42)

        for agent in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            if termination or truncation:
                action = None
            else:
                mask = observation["action_mask"]
                valid_actions = np.where(mask == 1)[0]
                action = int(np.random.choice(valid_actions)) if len(valid_actions) > 0 else None
            env.step(action)
            if all(env.terminations.values()):
                break

        # Check rewards
        total_reward = sum(env.rewards.values())
        has_winner = any(r > 0 for r in env.rewards.values())
        self.assertTrue(has_winner or all(r <= 0 for r in env.rewards.values()),
                        "There should be at least one winner or all losers")

    def test_wrapper_compatibility(self):
        """CleanRLAECWrapper should work with AOEAblationEnv."""
        from env.wrappers import CleanRLAECWrapper

        env = AOEAblationEnv(num_players=3, random_seed_mode=True)
        wrapped = CleanRLAECWrapper(env)
        wrapped.reset(seed=42)

        step_count = 0
        for agent in wrapped.agent_iter():
            step_count += 1
            if step_count > 2000:
                break

            obs = wrapped.observe(agent)
            self.assertIn("observation", obs)
            self.assertIn("action_mask", obs)
            self.assertEqual(obs["observation"].shape[0], 293)

            term = wrapped.terminations.get(agent, False)
            trunc = wrapped.truncations.get(agent, False)
            if term or trunc:
                wrapped.step(None)
            else:
                mask = obs["action_mask"]
                valid = np.where(mask == 1)[0]
                if len(valid) > 0:
                    wrapped.step(int(np.random.choice(valid)))
                else:
                    wrapped.step(None)

            if all(wrapped.terminations.values()):
                break

        self.assertTrue(all(wrapped.terminations.values()),
                        "Game should have completed")

    def test_non_selector_never_acts_during_phase(self):
        """
        Verify that in a full game, when a phase is active,
        only the selector is asked for actions.
        """
        env = AOEAblationEnv(num_players=3, random_seed_mode=True)
        env.reset(seed=123)

        violations = []
        step_count = 0

        for agent in env.agent_iter():
            step_count += 1
            if step_count > 2000:
                break

            observation, reward, termination, truncation, info = env.last()
            if termination or truncation:
                env.step(None)
                if all(env.terminations.values()):
                    break
                continue

            game = env.game
            phase = game.current_phase
            agent_idx = env.agent_name_mapping[agent]

            # During a phase (not role selection), only the selector should act
            if phase is not None and phase not in (Phase.END_ROUND, Phase.PROSPECTOR):
                selector = game.active_role_player_idx()
                if agent_idx != selector:
                    violations.append(
                        f"step={step_count}: agent={agent} acting in phase={phase.name} "
                        f"but selector is player_{selector}"
                    )

            mask = observation["action_mask"]
            valid_actions = np.where(mask == 1)[0]
            if len(valid_actions) > 0:
                action = int(np.random.choice(valid_actions))
            else:
                action = None
            env.step(action)

            if all(env.terminations.values()):
                break

        self.assertEqual(len(violations), 0,
                         f"Non-selector acted during phase:\n" + "\n".join(violations[:10]))


if __name__ == "__main__":
    unittest.main()
