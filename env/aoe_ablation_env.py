"""
AOE-Ablation Puerto Rico RL Environment.

PettingZoo AEC environment that uses AOEAblationGame instead of
PuertoRicoGame.  Only the player who selected a role gets to act
during that phase; all other players' turns are skipped at the
engine level.

This environment is used for the AOE-ablation experiment described
in §5.6 of the paper:  if naive self-play PPO converges in this
ablated environment (where Ξ_i = 0), it provides evidence that
AOE-induced non-stationarity (C3) is the root cause of learning
failure in the standard environment.
"""

from env.pr_env import PuertoRicoEnv
from env.aoe_ablation_engine import AOEAblationGame


class AOEAblationEnv(PuertoRicoEnv):
    """
    AOE-Ablation variant of PuertoRicoEnv.

    Identical interface and observation/action spaces; the only
    difference is the underlying game engine (AOEAblationGame).
    """

    metadata = {'render.modes': ['human'], 'name': 'puerto_rico_aoe_ablation_v0'}

    def reset(self, seed=None, options=None):
        # Seed control (same as parent)
        final_seed = seed if self.random_seed_mode else self.fixed_seed
        if final_seed is not None:
            import random
            import numpy as np
            random.seed(final_seed)
            np.random.seed(final_seed)

        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}

        self.episode_metrics = {
            "role_selections": {r.name: 0 for r in __import__('configs.constants', fromlist=['Role']).Role},
            "role_selections_by_round": {},
            "player_stats": {}
        }

        # ── KEY CHANGE: use AOEAblationGame instead of PuertoRicoGame ──
        self.game = AOEAblationGame(self.num_players)
        self.game.start_game()
        self._game_step_count = 0

        from pettingzoo.utils.agent_selector import agent_selector
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = f"player_{self.game.current_player_idx}"

        for agent in self.agents:
            self.infos[agent] = self._get_info()
