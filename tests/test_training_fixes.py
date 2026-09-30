"""
Unit tests for the WS0-P1 training-validity fixes (revision ToG-2026-0183):

  defect 1 — terminal ±1 must reach every player's last transition, not only
             the game-ending actor's (dead-step patching)
  defect 2 — GAE must run per player with correct done alignment: a terminal
             step never bootstraps, and no value leaks across episodes
  defect 3 — egocentric observation: self block first, cyclic opponent order,
             relativized current_player / governor_idx scalars
  defect 7 — greedy (deterministic) evaluation path in PPOAgent
"""

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.pr_env import PuertoRicoEnv
from env.wrappers import CleanRLAECWrapper
from agents.ppo_agent import PPOAgent
from agents.heuristic_bots import RandomBot
from train_ppo import collect_rollout_one_env, compute_gae


class RandomPolicyStub(RandomBot):
    """RandomBot extended with get_value so it can drive collect_rollout_one_env."""

    def get_value(self, obs_t):
        return torch.zeros((obs_t.shape[0], 1))


def _episode_slices(done):
    """[(start, end_inclusive)] index pairs of completed episodes in a buffer."""
    out, start = [], 0
    for i, d in enumerate(done):
        if d == 1.0:
            out.append((start, i))
            start = i + 1
    return out


# ── defect 2: GAE ─────────────────────────────────────────────────────────────

def test_gae_terminal_step_does_not_bootstrap():
    rew  = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    val  = np.array([0.5, 0.5, 0.7], dtype=np.float32)
    done = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    adv, ret = compute_gae(rew, val, done, bootstrap_val=9.0,
                           gamma=1.0, gae_lambda=0.95)
    # t=1 ended its episode: return equals the terminal reward exactly
    assert ret[1] == pytest.approx(1.0)
    assert adv[1] == pytest.approx(0.5)
    # t=2 opens the next episode and bootstraps from bootstrap_val only
    assert adv[2] == pytest.approx(9.0 - 0.7)
    # t=0 chains only within its own episode
    assert adv[0] == pytest.approx((val[1] - val[0]) + 0.95 * adv[1])


def test_gae_no_leak_across_episodes():
    rew  = np.array([0.0, -1.0, 0.0, 0.0], dtype=np.float32)
    val  = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    done = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    adv1, _ = compute_gae(rew, val, done, 0.0, 1.0, 0.95)
    val2 = val.copy()
    val2[2:] += 100.0  # perturb the NEXT episode's values and the bootstrap
    adv2, _ = compute_gae(rew, val2, done, 55.0, 1.0, 0.95)
    np.testing.assert_allclose(adv1[:2], adv2[:2], rtol=1e-6)


# ── defect 1: terminal rewards for every player ──────────────────────────────

def test_selfplay_terminal_rewards_reach_all_players():
    torch.manual_seed(0)
    np.random.seed(0)
    # auto_seed_base fixes the decks (random_seed_mode alone draws fresh
    # entropy per episode, which made this test pass or fail by chance)
    env = CleanRLAECWrapper(PuertoRicoEnv(num_players=3, random_seed_mode=True,
                                          auto_seed_base=0))
    stub = RandomPolicyStub()

    traj, boots, ep_wins, _, _ = collect_rollout_one_env(
        env, stub, num_steps=1400, device="cpu", training_mode="self_play")

    counts = {}
    for p, t in traj.items():
        done = np.asarray(t["done"], dtype=np.float32)
        rew  = np.asarray(t["rew"],  dtype=np.float32)
        slices = _episode_slices(done)
        counts[p] = len(slices)
        for s, e in slices:
            # exactly one terminal reward per player per episode, at the end
            assert rew[e] in (1.0, -1.0)
            assert np.all(rew[s:e] == 0.0)
        tail_start = (slices[-1][1] + 1) if slices else 0
        assert np.all(rew[tail_start:] == 0.0)

    # all players complete the same episodes (they terminate together)
    assert len(set(counts.values())) == 1
    k = counts["player_0"]
    assert k >= 2, "rollout too short to cover complete episodes"
    assert len(ep_wins) == k

    # per-episode conservation: N_winners(>=1) minus N_losers over 3 players
    for j in range(k):
        terms = []
        for p, t in traj.items():
            done = np.asarray(t["done"], dtype=np.float32)
            rew  = np.asarray(t["rew"],  dtype=np.float32)
            s, e = _episode_slices(done)[j]
            terms.append(float(rew[e]))
        assert sum(terms) in (-1.0, 1.0, 3.0)
        assert terms.count(1.0) >= 1


def test_selfplay_rollout_ending_on_game_end_keeps_terminal_rewards():
    # A rollout that stops right after the game-ending action never reaches
    # the dead steps, so the terminal rewards must be patched and the game
    # logged after the loop.
    def rollout(num_steps):
        torch.manual_seed(0)
        np.random.seed(0)
        env = CleanRLAECWrapper(PuertoRicoEnv(num_players=3, random_seed_mode=True,
                                              auto_seed_base=0))
        out = collect_rollout_one_env(env, RandomPolicyStub(), num_steps=num_steps,
                                      device="cpu", training_mode="self_play")
        return env, out

    # stored transitions up to and including the action that ends game 1
    _, (traj, _, _, _, _) = rollout(1400)
    first_game = sum(_episode_slices(np.asarray(t["done"]))[0][1] + 1
                     for t in traj.values())

    env, (traj, boots, ep_wins, _, _) = rollout(first_game)
    assert all(env.terminations.values())      # stopped on the game-ending step
    assert len(ep_wins) == 1                   # the game is logged once
    terms = []
    for p, t in traj.items():
        assert t["done"][-1] == 1.0
        assert t["rew"][-1] in (1.0, -1.0)
        assert boots[p] == 0.0
        terms.append(t["rew"][-1])
    assert sum(terms) in (-1.0, 1.0, 3.0)
    assert terms.count(1.0) >= 1


def test_fixed_random_every_episode_carries_terminal():
    torch.manual_seed(1)
    np.random.seed(1)
    env = CleanRLAECWrapper(PuertoRicoEnv(num_players=3, random_seed_mode=True))
    stub = RandomPolicyStub()

    traj, boots, ep_wins, _, _ = collect_rollout_one_env(
        env, stub, num_steps=700, device="cpu", training_mode="fixed_random")

    assert set(traj.keys()) == {"player_0"}
    t = traj["player_0"]
    assert len(t["obs"]) == 700

    done = np.asarray(t["done"], dtype=np.float32)
    rew  = np.asarray(t["rew"],  dtype=np.float32)
    slices = _episode_slices(done)
    # enough episodes that some ended on an opponent's turn w.h.p. — the case
    # the old collector silently dropped (no done, no reward for player_0)
    assert len(slices) >= 3
    assert len(ep_wins) == len(slices)

    for j, (s, e) in enumerate(slices):
        assert rew[e] in (1.0, -1.0)
        assert np.all(rew[s:e] == 0.0)
        # terminal reward agrees with the win flag computed from scores
        assert (rew[e] == 1.0) == (ep_wins[j] == 1.0)


# ── defect 3: egocentric observation ─────────────────────────────────────────

def _advance_base_env(base, n_real_steps, rng):
    base.reset()
    steps = 0
    while steps < n_real_steps:
        a = base.agent_selection
        if base.terminations.get(a, False) or base.truncations.get(a, False):
            base.step(None)
            if not base.agents:
                base.reset()
            continue
        valid = np.where(base.valid_action_mask())[0]
        base.step(int(rng.choice(valid)))
        steps += 1


def test_egocentric_rotation_consistency():
    rng = np.random.default_rng(7)
    base = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    _advance_base_env(base, 120, rng)

    legacy = CleanRLAECWrapper(base, egocentric=False)
    ego    = CleanRLAECWrapper(base, egocentric=True)
    g, d, n = ego._global_dim, ego._player_dim, 3
    assert (g, d) == (74, 73)

    flat_abs = {p: legacy.observe(p)["observation"] for p in base.possible_agents}
    # legacy layout: every seat sees the identical vector (the original defect)
    assert np.array_equal(flat_abs["player_0"], flat_abs["player_1"])
    assert np.array_equal(flat_abs["player_0"], flat_abs["player_2"])

    cur_off = ego._global_offsets["current_player"]
    gov_off = ego._global_offsets["governor_idx"]

    for i, p in enumerate(base.possible_agents):
        fe = ego.observe(p)["observation"]
        fa = flat_abs[p]

        # global block identical except the two relativized index scalars
        gmask = np.ones(g, dtype=bool)
        gmask[[cur_off, gov_off]] = False
        np.testing.assert_array_equal(fe[:g][gmask], fa[:g][gmask])
        assert fe[cur_off] == (int(fa[cur_off]) - i) % n
        assert fe[gov_off] == (int(fa[gov_off]) - i) % n

        # player blocks rotated self-first, preserving cyclic turn order
        for rel in range(n):
            src = (i + rel) % n
            np.testing.assert_array_equal(
                fe[g + rel * d: g + (rel + 1) * d],
                fa[g + src * d: g + (src + 1) * d])

    # for player_0 the transform is the identity (legacy-compatible view)
    np.testing.assert_array_equal(
        ego.observe("player_0")["observation"], flat_abs["player_0"])


def test_self_only_zeroes_opponents_in_egocentric_layout():
    rng = np.random.default_rng(11)
    base = PuertoRicoEnv(num_players=3, random_seed_mode=True)
    _advance_base_env(base, 60, rng)

    legacy = CleanRLAECWrapper(base, egocentric=False)
    so     = CleanRLAECWrapper(base, obs_mode='self_only', egocentric=True)
    g, d = so._global_dim, so._player_dim

    flat_abs = {p: legacy.observe(p)["observation"] for p in base.possible_agents}
    for i, p in enumerate(base.possible_agents):
        f = so.observe(p)["observation"]
        # own block kept (block 0 == absolute block i), opponents zeroed
        np.testing.assert_array_equal(f[g: g + d],
                                      flat_abs[p][g + i * d: g + (i + 1) * d])
        assert np.all(f[g + d:] == 0.0)


# ── defect 7: greedy evaluation path ─────────────────────────────────────────

def test_ppo_greedy_deterministic_and_masked():
    torch.manual_seed(3)
    agent = PPOAgent(obs_dim=293, action_dim=200)
    agent.eval()
    obs  = torch.randn(1, 293)
    mask = torch.zeros(1, 200)
    valid = [4, 17, 99, 154]
    mask[0, valid] = 1.0

    with torch.no_grad():
        a1, _, _, _ = agent.get_action_and_value(obs, mask, deterministic=True)
        a2, _, _, _ = agent.get_action_and_value(obs, mask, deterministic=True)
        feats  = agent._shared_features(obs)
        logits = agent.actor_head(feats)
        masked = torch.where(mask > 0.5, logits,
                             torch.tensor(-1e8, dtype=logits.dtype))
        assert int(a1) == int(a2) == int(masked.argmax())
        assert int(a1) in valid

        # sampling path still respects the mask
        for _ in range(20):
            s, _, _, _ = agent.get_action_and_value(obs, mask)
            assert int(s) in valid
