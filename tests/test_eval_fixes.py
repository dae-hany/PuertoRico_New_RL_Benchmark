"""
Unit tests for the WS0-P2 baseline/evaluation fixes (revision ToG-2026-0183):

  defect 4 — AVA's ε-exploration must be OFF in eval mode and use a private RNG
  defect 5 — MCTS simulations must not see the face-down deck's true order or
             replay the real engine's RNG state (determinization)
  defect 6 — seeding: per-game engine RNG; reset(seed) reproducible; the env
             never touches the global random / np.random state
  defect 8 — tie counting unified: every player sharing first place is a win
"""

import copy
import os
import random
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.aoe_ablation_env import AOEAblationEnv
from env.wrappers import CleanRLAECWrapper
from agents.action_value_agent import ActionValueAgent
from agents.heuristic_bots import RandomBot
from agents.mcts_agent import MCTSAgent


# ── defect 6: seeding ─────────────────────────────────────────────────────────

def _deal_fingerprint(env):
    g = env.game
    return (g.governor_idx, tuple(g.plantation_stack),
            tuple(g.face_up_plantations),
            tuple(tuple(t.tile_type for t in p.island_board if t.tile_type is not None)
                  for p in g.players))


def test_reset_seed_reproducible():
    env = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    env.reset(seed=123)
    fp1 = _deal_fingerprint(env)
    env.reset(seed=123)
    assert _deal_fingerprint(env) == fp1
    env.reset(seed=124)
    assert _deal_fingerprint(env) != fp1


def test_reset_unseeded_varies_between_episodes():
    env = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    env.reset()
    fp1 = _deal_fingerprint(env)
    env.reset()
    fp2 = _deal_fingerprint(env)
    # plantation stack is ~50 tiles; identical consecutive shuffles would
    # indicate the fixed-seed trap (make_env(seed=None) → same deal forever)
    assert fp1 != fp2


def test_auto_seed_base_reproducible_run():
    fps = []
    for _ in range(2):
        env = PuertoRicoEnv(num_players=3, random_seed_mode=True,
                            auto_seed_base=777_000)
        run = []
        for _ in range(3):
            env.reset()
            run.append(_deal_fingerprint(env))
        fps.append(run)
    assert fps[0] == fps[1]
    # consecutive episodes within a run still differ
    assert fps[0][0] != fps[0][1]


def test_env_never_touches_global_rng():
    random.seed(42)
    np.random.seed(42)
    expected_py = random.Random(42).random()
    np_probe = np.random.RandomState(42).rand()

    env = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    env.reset(seed=99)
    env.reset()
    abl = AOEAblationEnv(num_players=3, random_seed_mode=True)
    abl.reset(seed=99)

    assert random.random() == pytest.approx(expected_py)
    assert np.random.rand() == pytest.approx(np_probe)


def test_ablation_env_seeding_matches_interface():
    abl = AOEAblationEnv(num_players=3, random_seed_mode=True)
    abl.reset(seed=55)
    fp1 = _deal_fingerprint(abl)
    abl.reset(seed=55)
    assert _deal_fingerprint(abl) == fp1
    assert type(abl.game).__name__ == "AOEAblationGame"


# ── defect 4: AVA evaluation determinism ─────────────────────────────────────

def _ava_state():
    base = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    base.reset(seed=5)
    mask = base.valid_action_mask().astype(np.float32)
    assert mask.sum() >= 2, "need a state with a real choice"
    obs_t  = torch.zeros((1, 293))
    mask_t = torch.FloatTensor(mask).unsqueeze(0)
    return base, obs_t, mask_t


def test_ava_eval_mode_is_deterministic():
    base, obs_t, mask_t = _ava_state()
    ava = ActionValueAgent(seed=0)
    ava.set_env(base)
    ava.eval()
    actions = set()
    for _ in range(10):
        a, _, _, _ = ava.get_action_and_value(obs_t, mask_t)
        actions.add(int(a.item()))
    assert len(actions) == 1


def test_ava_training_mode_explores_with_private_rng():
    base, obs_t, mask_t = _ava_state()
    ava = ActionValueAgent(epsilon=1.0, seed=7)
    ava.set_env(base)
    ava.train()
    greedy = ActionValueAgent(seed=7)
    greedy.set_env(base)
    greedy.eval()
    g, _, _, _ = greedy.get_action_and_value(obs_t, mask_t)

    saw_nongreedy = False
    np.random.seed(3)
    before = np.random.get_state()[1].copy()
    for _ in range(30):
        a, _, _, _ = ava.get_action_and_value(obs_t, mask_t)
        if int(a.item()) != int(g.item()):
            saw_nongreedy = True
    after = np.random.get_state()[1].copy()

    assert saw_nongreedy, "ε=1.0 in train mode must leave the greedy action sometimes"
    # exploration consumed the agent's private RNG, not the global one
    assert np.array_equal(before, after)


# ── defect 5: MCTS determinization ───────────────────────────────────────────

def test_mcts_determinize_hides_deck_order_and_rng():
    env = CleanRLAECWrapper(PuertoRicoEnv(num_players=3, random_seed_mode=True))
    env.reset(seed=11)
    agent = MCTSAgent(num_simulations=1, seed=13)

    real_game = env.unwrapped.game
    real_stack_before = list(real_game.plantation_stack)
    real_rng_state = real_game.rng.getstate()

    sim = copy.deepcopy(env)
    agent._determinize(sim)
    sim_game = sim.unwrapped.game

    # same multiset (deck composition is public), different order (w.h.p.)
    assert sorted(sim_game.plantation_stack) == sorted(real_stack_before)
    assert sim_game.plantation_stack != real_stack_before
    # simulation RNG decoupled from the real engine's RNG
    assert sim_game.rng.getstate() != real_rng_state
    # the real env is untouched
    assert real_game.plantation_stack == real_stack_before
    assert real_game.rng.getstate() == real_rng_state


# ── defect 8 + protocol: end-to-end evaluation determinism ──────────────────

def test_evaluate_seeded_and_tie_rule():
    from evaluate import evaluate

    results = []
    for _ in range(2):
        torch.manual_seed(0)
        agents = [RandomBot(), RandomBot(), RandomBot()]
        r = evaluate(agents, n_games=3, tokens=["random"] * 3,
                     device="cpu", seed_offset=100)
        results.append(r)

    assert results[0]["win_rates"] == results[1]["win_rates"]
    assert results[0]["mean_vp"] == results[1]["mean_vp"]
    assert "tie_games" in results[0]
    # tie-as-win-for-all: total wins ≥ n_games
    total_wins = sum(results[0]["win_rates"]) * results[0]["n_games"]
    assert total_wins >= results[0]["n_games"] - 1e-9
