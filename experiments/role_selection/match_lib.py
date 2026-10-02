"""Agents and single games for the match evaluations (PROTOCOL.md B6, C, D).

An agent spec is a dict:
  {"kind": "ppo", "checkpoint": path}                 PPO policy, greedy
  {"kind": "ava"}                                       greedy AVA
  {"kind": "rs", "learner": path, "inphase": path}      role selection by the
                                                        learner (greedy), every
                                                        other decision by inphase
  {"kind": "random_roles", "inphase": path}             uniform role selection
                                                        (keyed draw), inphase else
"""
from __future__ import annotations

import hashlib

import rc_common as C
from common import keyed_uniform, winners_of

import numpy as np

import xi_measure as X
from configs.constants import Phase
from evaluate import SEATINGS, make_env

STEP_LIMIT = 20000
_CACHE: dict = {}


def _ppo(path):
    if path not in _CACHE:
        _CACHE[path] = C.load_ppo(path)
    return _CACHE[path]


def _ava():
    from agents.action_value_agent import ActionValueAgent
    return ActionValueAgent(seed=0).eval()


class Agent:
    def __init__(self, spec: dict):
        self.spec = spec
        kind = spec["kind"]
        if kind == "ppo":
            self.main = _ppo(spec["checkpoint"])
        elif kind == "ava":
            self.main = _ava()
        elif kind in ("rs", "random_roles"):
            self.inphase = _ppo(spec["inphase"])
            self.learner = _ppo(spec["learner"]) if kind == "rs" else None
        else:
            raise ValueError(kind)

    def act(self, env, ctx) -> int:
        kind = self.spec["kind"]
        if kind in ("ppo", "ava"):
            return X._proxy_action(env, self.main)
        game = env.unwrapped.game
        if game.current_phase != Phase.END_ROUND:
            return X._proxy_action(env, self.inphase)
        if kind == "rs":
            return X._proxy_action(env, self.learner)
        mask = env.observe(env.agent_selection)["action_mask"]
        legal = [a for a in range(6) if mask[a] > 0.5]
        u = keyed_uniform("rs-random-roles", ctx["deck"], ctx["permutation"],
                          game.round_number, ctx["seat"])
        return legal[int(u * len(legal))]


def play(focal: Agent, opponents: list, deck: int, permutation: int) -> dict:
    """One standard game; the focal agent takes the seat given by the
    permutation, as in eval_conditions.episode."""
    env = make_env()
    env.reset(seed=deck)
    game = env.unwrapped.game
    seating = SEATINGS[permutation]
    agents = [focal, *opponents]
    focal_seat = seating.index(0)
    seated = [agents[i] for i in seating]
    steps = 0
    signature = hashlib.sha256()
    while env.agents:
        name = env.agent_selection
        if env.terminations[name] or env.truncations[name]:
            env.step(None)
            continue
        if steps >= STEP_LIMIT:
            break
        who = env.unwrapped.agent_name_mapping[name]
        action = seated[who].act(env, {"deck": deck, "permutation": permutation, "seat": who})
        signature.update(f"{steps},{who},{action};".encode())
        env.step(action)
        steps += 1
    natural = not env.agents
    scores = game.get_scores()
    win = winners_of(scores)
    vp = [s[0] for s in scores]
    others = [vp[i] for i in range(3) if i != focal_seat]
    return {"deck": deck, "permutation": permutation, "focal_seat": focal_seat,
            "natural_terminal": natural,
            "win": int(focal_seat in win) if natural else None,
            "win_share": (1 / len(win) if focal_seat in win else 0.0) if natural else None,
            "vp_margin": vp[focal_seat] - sum(others) / 2,
            "vp_margin_best": vp[focal_seat] - max(others),
            "rounds": game.round_number, "steps": steps,
            "trace_sha256": signature.hexdigest()}
