import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import AECEnv
from pettingzoo.utils.wrappers import BaseWrapper

from configs.constants import BUILDING_DATA, BuildingType, TileType

class CleanRLAECWrapper(BaseWrapper):
    """
    Wrapper to make PuertoRicoEnv compatible with typical CleanRL PPO implementations.
    Specifically, this flattens the nested dictionary observation into a 1D array
    while keeping the action_mask available in the info dict or separate,
    depending on how CleanRL handles invalid action masking.

    Standard CleanRL MARL for PettingZoo expects the observation to be flattened.

    obs_mode:
      'full'      — all player states visible (default)
      'self_only' — opponent dims zeroed out; layout is [global(74)|self(73)|opp1(73)|opp2(73)]

    egocentric (default True):
      Rotates the per-player blocks so the observing player's own block comes
      first, followed by the other players in turn order
      ([global | self | self+1 | self+2] for 3P), and re-expresses the
      player-index scalars in the global block (current_player, governor_idx)
      relative to the observer. Without this, every seat receives an identical
      vector and self-identity is only recoverable from the absolute
      current_player scalar. For player_0 the transform is the identity, so
      fixed-seat player_0 policies see the same layout either way.
      Set egocentric=False only to evaluate checkpoints trained on the legacy
      absolute layout.
    """

    def __init__(self, env: AECEnv, obs_mode='full', egocentric: bool = True):
        super().__init__(env)
        # obs_mode is a property of the OBSERVER, so it may be given per seat as
        # a list/tuple (seat order) to evaluate policies trained under different
        # observation modes in the same game. A single string applies to all.
        if isinstance(obs_mode, (list, tuple)):
            assert len(obs_mode) == len(env.possible_agents), \
                f"per-seat obs_mode needs {len(env.possible_agents)} entries"
            self._obs_mode_by_seat = list(obs_mode)
        else:
            self._obs_mode_by_seat = None
        for m in (obs_mode if isinstance(obs_mode, (list, tuple)) else [obs_mode]):
            assert m in ('full', 'self_only'), f"Unknown obs_mode: {m}"
        self.obs_mode = obs_mode if not isinstance(obs_mode, (list, tuple)) else obs_mode[0]
        self.egocentric = egocentric
        self.n_players = len(env.possible_agents)

        # Flatten the observation space, except the action_mask
        self._orig_obs_space = env.observation_space(env.possible_agents[0])

        # Calculate flattened size
        self._flat_size = self._get_flat_size(self._orig_obs_space["observation"])

        # Flat-layout geometry, derived from the same sorted-key order used by
        # _flatten_obs: [global | player_0 | player_1 | ...]
        gs_space = self._orig_obs_space["observation"]["global_state"]
        self._global_offsets = {}
        offset = 0
        for key in sorted(gs_space.spaces.keys()):
            size = int(self._get_flat_size(gs_space.spaces[key]))
            self._global_offsets[key] = offset
            offset += size
        self._global_dim = offset
        self._player_dim = int(self._get_flat_size(
            self._orig_obs_space["observation"]["players"][env.possible_agents[0]]))

        # Redefine observation spaces
        self.observation_spaces = {}
        for agent in env.possible_agents:
            self.observation_spaces[agent] = spaces.Dict({
                "observation": spaces.Box(low=-np.inf, high=np.inf, shape=(self._flat_size,), dtype=np.float32),
                "action_mask": self._orig_obs_space["action_mask"]
            })
            
    def _get_flat_size(self, space):
        if isinstance(space, spaces.Box):
            return np.prod(space.shape)
        elif isinstance(space, spaces.MultiBinary):
            return np.prod(space.shape) if isinstance(space.shape, tuple) else space.n
        elif isinstance(space, spaces.Dict):
            return sum(self._get_flat_size(s) for s in space.spaces.values())
        return 0
        
    def _flatten_obs(self, obs_dict):
        flat_arrays = []
        
        # Global state
        global_state = obs_dict["global_state"]
        for key in sorted(global_state.keys()):
            flat_arrays.append(global_state[key].flatten())
            
        # Player states
        players = obs_dict["players"]
        for p_key in sorted(players.keys()):
            p_state = players[p_key]
            for key in sorted(p_state.keys()):
                flat_arrays.append(p_state[key].flatten())
                
        return np.concatenate(flat_arrays).astype(np.float32)

    def _to_egocentric(self, flat_obs: np.ndarray, self_idx: int) -> np.ndarray:
        """Rotate player blocks self-first and relativize player-index scalars."""
        if self_idx == 0:
            return flat_obs
        out = flat_obs.copy()
        g, d, n = self._global_dim, self._player_dim, self.n_players
        for rel in range(n):
            src = (self_idx + rel) % n
            out[g + rel * d: g + (rel + 1) * d] = flat_obs[g + src * d: g + (src + 1) * d]
        for key in ("current_player", "governor_idx"):
            off = self._global_offsets[key]
            out[off] = float((int(flat_obs[off]) - self_idx) % n)
        return out

    def observe(self, agent: str):
        obs = self.env.observe(agent)
        flat_obs = self._flatten_obs(obs["observation"])
        p_idx = int(agent.split('_')[1])
        g, d, n = self._global_dim, self._player_dim, self.n_players

        if self.egocentric:
            flat_obs = self._to_egocentric(flat_obs, p_idx)

        mode = (self._obs_mode_by_seat[p_idx] if self._obs_mode_by_seat
                else self.obs_mode)
        if mode == 'self_only':
            # Zero out all opponent player dims; keep global + own player dims.
            flat_obs = flat_obs.copy()
            for j in range(n):
                # Egocentric layout puts self at block 0; legacy layout keeps
                # absolute seat order.
                if j != (0 if self.egocentric else p_idx):
                    lo = g + j * d
                    hi = lo + d
                    flat_obs[lo:hi] = 0.0

        return {
            "observation": flat_obs,
            "action_mask": obs["action_mask"]
        }

    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

class PBRSWrapper(BaseWrapper):
    """
    Potential-Based Reward Shaping Wrapper.
    Adds dense rewards to the base environment's sparse rewards based on
    the change in game potential Φ(s') - Φ(s).
    """
    def __init__(self, env: AECEnv, w_ship: float = 1.0, w_bldg: float = 1.0, w_doub: float = 1.0, gamma: float = 1.0):
        # gamma must match the training discount (paper: 1.0) or the shaping
        # is not policy-invariant.
        super().__init__(env)
        self.w_ship = w_ship
        self.w_bldg = w_bldg
        self.w_doub = w_doub
        self.gamma = gamma
        self._prev_potentials = {}
        
    def reset(self, seed=None, options=None):
        self.env.reset(seed=seed, options=options)
        self._prev_potentials = {
            f"player_{i}": self._compute_potential(i) for i in range(self.env.unwrapped.num_players)
        }
        
    def step(self, action):
        agent = self.env.agent_selection
        
        # Dead step check
        if self.env.terminations[agent] or self.env.truncations[agent]:
            self.env.step(action)
            return
            
        player_idx = self.env.unwrapped.agent_name_mapping[agent]
        
        self.env.step(action)

        # Add PBRS to the acting player. Φ(terminal) ≡ 0 is required for
        # policy invariance (Ng et al. 1999) — otherwise the potential's
        # final value leaks into the return.
        if self.env.terminations.get(agent, False) or self.env.truncations.get(agent, False):
            new_potential = 0.0
        else:
            new_potential = self._compute_potential(player_idx)
        old_potential = self._prev_potentials[f"player_{player_idx}"]

        shaping_reward = (self.gamma * new_potential) - old_potential

        self.env.rewards[agent] += shaping_reward
        
        # Update potentials for all players
        for i in range(self.env.unwrapped.num_players):
            self._prev_potentials[f"player_{i}"] = self._compute_potential(i)
            
    def _compute_potential(self, player_idx: int) -> float:
        game = self.env.unwrapped.game
        if game is None:
            return 0.0
            
        p = game.players[player_idx]
        
        # 1. Base components
        shipping_vp = p.vp_chips * self.w_ship
        building_vp = sum(BUILDING_DATA[b.building_type][1] for b in p.city_board) * self.w_bldg
        doubloons = p.doubloons * self.w_doub
        
        # 2. Large building anticipated bonus
        large_bonus_vp = 0.0
        if p.is_building_occupied(BuildingType.GUILDHALL):
            prod_count = sum(1 for b in p.city_board if 0 <= b.building_type.value <= 5)
            large_bonus_vp = (prod_count * 1.5) * self.w_bldg
        elif p.is_building_occupied(BuildingType.CITY_HALL):
            violet_count = sum(1 for b in p.city_board if 6 <= b.building_type.value <= 22)
            large_bonus_vp = (violet_count * 1.0) * self.w_bldg
        elif p.is_building_occupied(BuildingType.CUSTOMS_HOUSE):
            large_bonus_vp = (p.vp_chips // 4) * self.w_bldg
        elif p.is_building_occupied(BuildingType.RESIDENCE):
            island_count = sum(1 for t in p.island_board if t.tile_type != TileType.EMPTY)
            large_bonus_vp = (max(0, island_count - 9) * 1.5) * self.w_bldg
        elif p.is_building_occupied(BuildingType.FORTRESS):
            large_bonus_vp = (p.total_colonists_owned // 3) * self.w_bldg
            
        return shipping_vp + building_vp + doubloons + large_bonus_vp
