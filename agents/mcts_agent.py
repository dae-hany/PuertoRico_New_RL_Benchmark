"""
agents/mcts_agent.py — Max^N UCT Monte Carlo Tree Search agent for Puerto Rico.

Algorithm: UCT with Max^N value propagation for 3-player non-zero-sum games.

Each node stores a value vector V[0..2] — one estimate per player.
Selection at node n (acting player p):
    UCT_p(child) = V_p(child)/N(child) + C * sqrt(ln(N(n)) / N(child))
Rollout: uniform random from valid actions (or truncated at max_rollout_depth).
Backprop: full reward vector (+1 winner, -1 losers) propagated up the tree.

Interface (matches existing eval_baselines.py conventions):
    agent.get_action_and_value(obs_t, mask_t) -> (action_t, logp, entropy, value)
    agent.set_env(env)               <- called by evaluator before each turn
    agent.act(observation, agent_id, env_snapshot) -> int  (primary MCTS entry)
"""

import copy
import math
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

N_PLAYERS = 3
_LARGE = float("inf")


# ── Tree node ──────────────────────────────────────────────────────────────────

class _Node:
    """A node in the Max^N MCTS tree."""

    __slots__ = ("parent", "action_taken", "acting_player",
                 "children", "untried_actions",
                 "visit_count", "value_sum")

    def __init__(self, parent=None, action_taken: Optional[int] = None,
                 acting_player: int = 0):
        self.parent        = parent
        self.action_taken  = action_taken   # action that led here from parent
        self.acting_player = acting_player  # player index who acts at this node
        self.children      = {}             # action_int -> _Node
        self.untried_actions: Optional[list] = None  # set on first visit
        self.visit_count   = 0
        self.value_sum     = np.zeros(N_PLAYERS, dtype=np.float32)

    @property
    def q(self) -> np.ndarray:
        if self.visit_count == 0:
            return np.zeros(N_PLAYERS, dtype=np.float32)
        return self.value_sum / self.visit_count

    def is_fully_expanded(self) -> bool:
        return self.untried_actions is not None and len(self.untried_actions) == 0

    def uct_child(self, c_uct: float) -> "_Node":
        """Return child maximising UCT for self.acting_player."""
        p = self.acting_player
        log_n = math.log(self.visit_count)
        best_score, best_child = -_LARGE, None
        for child in self.children.values():
            if child.visit_count == 0:
                score = _LARGE
            else:
                score = child.q[p] + c_uct * math.sqrt(log_n / child.visit_count)
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def best_action(self) -> int:
        """Return the most-visited child's action (robust child selection)."""
        return max(self.children, key=lambda a: self.children[a].visit_count)


# ── Environment helpers ────────────────────────────────────────────────────────

def _skip_dead(env) -> None:
    """Advance env past any terminated/truncated agents (dead steps)."""
    while env.agents:
        ag = env.agent_selection
        if env.terminations.get(ag, False) or env.truncations.get(ag, False):
            env.step(None)
        else:
            break


def _get_valid_actions(env) -> list:
    """Return list of valid action indices for the current agent."""
    ag   = env.agent_selection
    obs  = env.observe(ag)
    mask = obs["action_mask"] if isinstance(obs, dict) else obs
    return list(np.where(mask > 0.5)[0])


def _player_idx(env) -> int:
    """Integer index (0–2) of the current acting agent."""
    ag = env.agent_selection
    return env.unwrapped.agent_name_mapping[ag]


def _terminal_rewards(env) -> np.ndarray:
    """
    Extract terminal reward vector from a finished env.
    +1 for winner(s), -1 for losers (handles ties by splitting the win).
    """
    rewards = np.full(N_PLAYERS, -1.0, dtype=np.float32)
    base    = env.unwrapped
    scores  = base.game.get_scores()

    best_vp = max(s[0] for s in scores)
    best_tb = max(s[1] for s in scores if s[0] == best_vp)
    winners = [i for i, s in enumerate(scores)
               if s[0] == best_vp and s[1] == best_tb]
    share = 1.0 / len(winners)
    for w in winners:
        rewards[w] = share          # shared win if tie
    return rewards


def _heuristic_rewards(env) -> np.ndarray:
    """
    Proxy reward when rollout is truncated before game end.
    Ranks by current VP chips; top rank = +1, rest = -1.
    Falls back to zeros if game object not available.
    """
    try:
        base   = env.unwrapped
        scores = base.game.get_scores()
        vps    = [s[0] for s in scores]
        best   = max(vps)
        rewards = np.where(np.array(vps) == best, 1.0, -1.0).astype(np.float32)
        # Normalise: if all tied, return zeros to avoid bias
        if all(v == best for v in vps):
            rewards[:] = 0.0
        return rewards
    except Exception:
        return np.zeros(N_PLAYERS, dtype=np.float32)


# ── Rollout ────────────────────────────────────────────────────────────────────

def _random_rollout(env, max_depth: Optional[int], rng: np.random.Generator
                    ) -> np.ndarray:
    """
    Roll out env to completion (or max_depth steps) using uniform random policy.
    Returns reward vector shaped (N_PLAYERS,).
    """
    steps = 0
    while env.agents:
        _skip_dead(env)
        if not env.agents:
            break
        if max_depth is not None and steps >= max_depth:
            return _heuristic_rewards(env)
        valid = _get_valid_actions(env)
        if not valid:
            # Shouldn't happen, but failsafe: pass
            env.step(15)
        else:
            env.step(int(rng.choice(valid)))
        steps += 1
    return _terminal_rewards(env)


# ── MCTSAgent ──────────────────────────────────────────────────────────────────

class MCTSAgent(nn.Module):
    """
    Max^N UCT MCTS agent for Puerto Rico (3-player, non-zero-sum).

    Parameters
    ----------
    num_simulations : int
        Compute budget: number of select→expand→rollout→backprop cycles per move.
    c_uct : float
        UCT exploration constant (default sqrt(2) ≈ 1.414).
    max_rollout_depth : int or None
        Cap rollout length to this many steps; use heuristic reward if game
        hasn't ended. None = run to completion (accurate but slower).
        Use ~100–200 to stay under 5 s/move with num_simulations=200.
    seed : int
        RNG seed for reproducibility.
    """

    def __init__(self, num_simulations: int = 200, c_uct: float = math.sqrt(2),
                 max_rollout_depth: Optional[int] = None, seed: int = 42):
        super().__init__()
        self.num_simulations  = num_simulations
        self.c_uct            = c_uct
        self.max_rollout_depth = max_rollout_depth
        self._rng             = np.random.default_rng(seed)
        self._env_ref         = None   # set via set_env()

    # ── PettingZoo evaluation interface ──────────────────────────────────────

    def set_env(self, env) -> None:
        """Called by the evaluator before each turn to provide env reference."""
        self._env_ref = env

    def get_action_and_value(self, obs_t: torch.Tensor, mask_t: torch.Tensor,
                              action: torch.Tensor = None):
        """
        Compatibility shim matching the shared agent interface used in
        eval_baselines.py / evaluate.py.

        obs_t : (1, 293) float32  — unused (MCTS uses env_snapshot)
        mask_t: (1, 200) float32  — used only as fallback if no env_ref
        Returns (action_t, logp, entropy, value) — logp/entropy/value are dummies.
        """
        if self._env_ref is None:
            # Fallback: random valid action (shouldn't happen in normal eval)
            mask = mask_t.squeeze(0).cpu().numpy()
            valid = list(np.where(mask > 0.5)[0])
            act = int(self._rng.choice(valid)) if valid else 0
        else:
            env = self._env_ref
            ag  = env.agent_selection
            obs = env.observe(ag)
            act = self.act(obs, ag, env)

        act_t = torch.tensor([act], dtype=torch.long)
        dummy = torch.zeros(1, dtype=torch.float32)
        return act_t, dummy, dummy, dummy

    # ── Core MCTS ─────────────────────────────────────────────────────────────

    def act(self, observation: dict, agent_id: str, env_snapshot) -> int:
        """
        Run num_simulations MCTS iterations from env_snapshot and return
        the best action for agent_id.

        observation : dict with 'observation' and 'action_mask'
        agent_id    : current agent string, e.g. 'player_0'
        env_snapshot: live (or deepcopy'd) env at the current decision point.
                      Will NOT be modified; each simulation deepcopies from it.
        Returns     : action index (int)
        """
        # Initialise root
        p_root = env_snapshot.unwrapped.agent_name_mapping[agent_id]
        root   = _Node(acting_player=p_root)
        mask   = observation["action_mask"]
        root.untried_actions = list(np.where(mask > 0.5)[0])

        if not root.untried_actions:
            return 15  # only valid action is pass

        for _ in range(self.num_simulations):
            sim = copy.deepcopy(env_snapshot)
            node = root

            # 1. SELECTION — follow tree policy to a leaf
            while node.is_fully_expanded() and node.children:
                child = node.uct_child(self.c_uct)
                sim.step(child.action_taken)
                _skip_dead(sim)
                node = child
                if not sim.agents:
                    break

            # 2. EXPANSION — expand one untried action (unless terminal)
            if sim.agents and node.untried_actions:
                action = int(self._rng.choice(node.untried_actions))
                node.untried_actions.remove(action)

                sim.step(action)
                _skip_dead(sim)

                if sim.agents:
                    new_p    = _player_idx(sim)
                    new_obs  = sim.observe(sim.agent_selection)
                    new_mask = new_obs["action_mask"]
                    child    = _Node(parent=node, action_taken=action,
                                     acting_player=new_p)
                    child.untried_actions = list(np.where(new_mask > 0.5)[0])
                else:
                    child = _Node(parent=node, action_taken=action,
                                  acting_player=node.acting_player)
                    child.untried_actions = []

                node.children[action] = child
                node = child

            # 3. ROLLOUT — random playout from current sim state
            if sim.agents:
                rewards = _random_rollout(sim, self.max_rollout_depth, self._rng)
            else:
                rewards = _terminal_rewards(sim)

            # 4. BACKPROPAGATION
            n = node
            while n is not None:
                n.visit_count  += 1
                n.value_sum    += rewards
                n = n.parent

        if not root.children:
            # No simulations expanded a child (degenerate: 1 valid action)
            return root.untried_actions[0] if root.untried_actions else 15

        return root.best_action()
