"""
tests/test_p0_protocol.py — Protocol v2 / P0 changes (revision plan v3).

Pins:
  1. Bit-identical replay: the P0 changes (game_config plumbing, JSONL sink,
     episode_metrics return, depth sentinel, leaf hooks) are OBSERVER-ONLY —
     seeded Random×3 trajectories are unchanged vs pre-change fingerprints
     (captured on commit d5a9582, 2026-08-06).
  2. --mcts_depth <= 0 sentinel → uncapped rollouts.
  3. 'bc' agent token loads a PPO-architecture checkpoint from checkpoint_bc.
  4. evaluate.make_env accepts curriculum game_config (stage supply override).
  5. Paired-deck rotation: each deck seed replayed under all 6 permutations;
     per-game JSONL carries header + seating + episode_metrics.
  6. MCTS leaf_eval hook fires at truncation.
  7. Truncation reward scale unified with terminal (_winner_shares).
  8. PIMC root-K voting returns a legal action; K > sims rejected.
"""

import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import evaluate as ev
from agents.mcts_agent import (MCTSAgent, _heuristic_rewards,
                               _random_rollout, _terminal_rewards,
                               _winner_shares)
from agents.ppo_agent import PPOAgent
from configs.constants import BuildingType
from configs.curriculum import get_stage_config


# ── 1. bit-identical replay fingerprint (pre-change, commit d5a9582) ──────────

_FINGERPRINT = [
    {"seed": 0, "winners": [1], "vp": [10, 28, 17], "steps": 281},
    {"seed": 1, "winners": [2], "vp": [26, 32, 33], "steps": 430},
    {"seed": 2, "winners": [1], "vp": [23, 48, 28], "steps": 413},
    {"seed": 3, "winners": [2], "vp": [30, 31, 39], "steps": 354},
]


def test_replay_fingerprint_unchanged():
    torch.manual_seed(0)
    np.random.seed(0)
    agents = ev.build_agents(["random", "random", "random"], "", "cpu", seed=0)
    for fp in _FINGERPRINT:
        torch.manual_seed(fp["seed"])
        np.random.seed(fp["seed"])
        r = ev.run_episode(agents, fp["seed"], "cpu", greedy=True)
        assert r["winners"] == fp["winners"], f"seed {fp['seed']}: winners changed"
        assert r["total_vp"] == fp["vp"], f"seed {fp['seed']}: VPs changed"
        assert r["ep_steps"] == fp["steps"], f"seed {fp['seed']}: length changed"


# ── 2. depth sentinel ─────────────────────────────────────────────────────────

def test_mcts_depth_sentinel_zero_means_uncapped():
    agents = ev.build_agents(["mcts", "random", "random"], "", "cpu",
                             mcts_sims=4, mcts_depth=0, seed=0)
    assert agents[0].max_rollout_depth is None
    agents = ev.build_agents(["mcts", "random", "random"], "", "cpu",
                             mcts_sims=4, mcts_depth=100, seed=0)
    assert agents[0].max_rollout_depth == 100


# ── 3. bc token ───────────────────────────────────────────────────────────────

def test_bc_token_loads_checkpoint(tmp_path):
    ckpt = tmp_path / "bc_tiny.pt"
    torch.save({"model_state": PPOAgent(obs_dim=293, action_dim=200).state_dict(),
                "step": 0}, ckpt)
    agents = ev.build_agents(["bc", "random", "random"], "", "cpu",
                             checkpoint_bc=str(ckpt), seed=0)
    assert isinstance(agents[0], PPOAgent)
    assert not agents[0].training  # .eval() applied
    with pytest.raises(ValueError):
        ev.build_agents(["bc", "random", "random"], "", "cpu",
                        checkpoint_bc=None, seed=0)


# ── 4. curriculum stage in eval env ───────────────────────────────────────────

def test_make_env_accepts_stage_config():
    cfg = get_stage_config(1)
    env = ev.make_env(game_config=cfg)
    env.reset(seed=7)
    obs = env.observe("player_0")
    assert obs["observation"].shape == (293,)
    assert obs["action_mask"].shape == (200,)
    allowed = cfg["allowed_buildings"]
    supply = env.unwrapped.game.building_supply
    for b, count in supply.items():
        if b in (BuildingType.EMPTY, BuildingType.OCCUPIED_SPACE):
            continue
        if b not in allowed:
            assert count == 0, f"stage-1 supply contains excluded {b.name}"


# ── 5. paired decks + JSONL sink ──────────────────────────────────────────────

def test_paired_decks_and_jsonl(tmp_path):
    log_path = tmp_path / "games.jsonl"
    torch.manual_seed(0)
    np.random.seed(0)
    agents = ev.build_agents(["random", "random", "random"], "", "cpu", seed=0)
    result = ev.evaluate(agents, 12, ["random", "random", "random"], "cpu", 0,
                         rotate_seats=True, paired_decks=True,
                         game_log_path=str(log_path),
                         provenance={"commit": "test"})
    assert result["paired_decks"] is True

    lines = [json.loads(l) for l in log_path.read_text().splitlines()]
    header, games = lines[0], lines[1:]
    assert header["type"] == "header" and header["paired_decks"] is True
    assert header["commit"] == "test"
    assert len(games) == 12
    # Each of 2 deck seeds appears under all 6 permutations exactly once.
    by_seed = {}
    for g in games:
        by_seed.setdefault(g["env_seed"], []).append(g["perm"])
    assert set(by_seed.keys()) == {0, 1}
    for perms in by_seed.values():
        assert sorted(perms) == [0, 1, 2, 3, 4, 5]
    # episode_metrics threaded through with the expected fields.
    m = games[0]["episode_metrics"]
    assert m is not None and "role_selections" in m and "player_stats" in m

    with pytest.raises(ValueError):
        ev.evaluate(agents, 6, ["random"] * 3, "cpu", 0,
                    rotate_seats=False, paired_decks=True)


# ── 6. leaf_eval hook ─────────────────────────────────────────────────────────

def test_leaf_hook_fires_at_truncation():
    env = ev.make_env()
    env.reset(seed=3)
    marker = np.array([9.0, 8.0, 7.0], dtype=np.float32)
    out = _random_rollout(env, max_depth=0, rng=np.random.default_rng(0),
                          leaf_fn=lambda e: marker)
    assert np.array_equal(out, marker)


# ── 7. truncation/terminal reward scale unified ───────────────────────────────

class _StubEnv:
    class _Base:
        class _Game:
            def __init__(self, scores):
                self._scores = scores

            def get_scores(self):
                return self._scores

        def __init__(self, scores):
            self.game = self._Game(scores)

    def __init__(self, scores):
        self.unwrapped = self._Base(scores)


def test_truncation_reward_scale_matches_terminal():
    two_way = _StubEnv([(30, 5), (30, 5), (20, 1)])
    np.testing.assert_allclose(_heuristic_rewards(two_way), [0.5, 0.5, -1.0])
    np.testing.assert_allclose(_heuristic_rewards(two_way),
                               _terminal_rewards(two_way))

    all_tied = _StubEnv([(30, 5), (30, 5), (30, 5)])
    np.testing.assert_allclose(_heuristic_rewards(all_tied), [1 / 3] * 3)

    tb_breaks = _StubEnv([(30, 5), (30, 7), (20, 0)])
    np.testing.assert_allclose(_heuristic_rewards(tb_breaks), [-1.0, 1.0, -1.0])

    assert np.allclose(_winner_shares([(10, 0), (28, 3), (17, 1)]),
                       [-1.0, 1.0, -1.0])


# ── 8. PIMC root-K voting ─────────────────────────────────────────────────────

def test_pimc_k_returns_legal_action():
    env = ev.make_env()
    env.reset(seed=11)
    ag_name = env.agent_selection
    obs = env.observe(ag_name)
    agent = MCTSAgent(num_simulations=10, num_determinizations=5,
                      max_rollout_depth=3, seed=1)
    action = agent.act(obs, ag_name, env)
    valid = set(np.where(obs["action_mask"] > 0.5)[0])
    assert action in valid

    with pytest.raises(ValueError):
        MCTSAgent(num_simulations=4, num_determinizations=8)
