"""
AOE-Ablation Puerto Rico RL Environment.

PettingZoo AEC environment that uses AOEAblationGame instead of
PuertoRicoGame.  Only the player who selected a role gets to act
during that phase; all other players' turns are skipped at the
engine level.

This environment is the counterfactual control for the within-phase
opportunity-sharing channel: the granted-action gain to non-selectors
is removed at the engine level (see env/aoe_ablation_engine.py — the
game remains a coupled multi-player game; this is NOT a decomposition
into single-agent MDPs). It doubles as the executable selector-solo
baseline underlying the Ξ measurement study.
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

    def _make_game(self, rng):
        return AOEAblationGame(self.num_players, rng=rng,
                               game_config=self.game_config)
