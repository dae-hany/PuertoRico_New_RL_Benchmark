"""Synthetic-data tests of analyze.py (PROTOCOL.md A8). No real data is read.

    venv/bin/python -m pytest experiments/role_selection/role_choice/test_analyze.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402


def synthetic(true_S, true_A, true_D, n_states=200, R=2, K=48, seed=0, legal_roles=(0, 2, 5)):
    """Bernoulli rollouts with the given true win probabilities per role."""
    rng = np.random.default_rng(seed)
    legal = np.zeros((n_states, 6), bool)
    legal[:, list(legal_roles)] = True
    x = np.full((R, n_states, 6, 3, K), np.nan)
    for b, true in enumerate((true_S, true_A, true_D)):
        for phi, p in true.items():
            x[:, :, phi, b, :] = (rng.random((R, n_states, K)) < p).astype(float)
    return x, legal


def quantities(x, legal):
    m = A.fold_means(x)
    Q = A.core(m, legal)
    Q["m"] = m
    return Q


def test_same_structure_gives_no_loss():
    true = {0: 0.6, 2: 0.4, 5: 0.3}
    x, legal = synthetic(true, true, true, n_states=400)
    Q = quantities(x, legal)
    assert abs(Q["R_A"].mean()) < 0.01
    assert abs(Q["R_D"].mean()) < 0.01
    assert 0.10 < Q["R_U"].mean() < 0.167  # 24-rollout selection is noisy


def test_planted_reversal_is_recovered():
    S = {0: 0.6, 2: 0.4, 5: 0.3}
    Ab = {0: 0.4, 2: 0.7, 5: 0.3}          # A prefers role 2, S prefers role 0
    x, legal = synthetic(S, Ab, S, n_states=400, K=2000)
    m = np.stack([np.nanmean(x[..., :1000], -1), np.nanmean(x[..., 1000:], -1)], -1)
    Q = A.core(m, legal)
    assert abs(Q["R_A"].mean() - 0.2) < 0.01
    assert Q["rev_A"].mean() > 0.99
    assert abs(Q["R_D"].mean()) < 0.01
    assert Q["noise"].mean() < 0.01


def test_ties_and_constant_states():
    legal = np.zeros((1, 6), bool)
    legal[0, [0, 1, 2]] = True
    m = np.full((1, 1, 6, 3, 2), np.nan)
    m[0, 0, [0, 1, 2], :, :] = 1.0          # every role wins in every version
    Q = A.core(m, legal)
    assert Q["R_U"][0, 0] == 0.0
    assert not Q["rev_A"].any() and not Q["drel"].any()
    assert Q["R_A"][0, 0] == 0.0
    # a tie between two best roles is a uniform mixture
    m[0, 0, 2, 0, :] = 0.0
    m[0, 0, 0, 1, :] = 0.5                  # A prefers 1 and 2 over 0
    m[0, 0, 1, 1, :] = 0.9
    m[0, 0, 2, 1, :] = 0.9
    Q = A.core(m, legal)
    # S-best = {0, 1} (value 1), A-best = {1, 2}: mixture value (1 + 0) / 2
    assert np.isclose(Q["R_A"][0, 0], 1.0 - 0.5)
    assert not Q["rev_A"].any()             # role 1 is best under both


def test_policy_terms():
    S = {0: 0.7, 2: 0.4, 5: 0.2}
    Ab = {0: 0.3, 2: 0.8, 5: 0.2}
    x, legal = synthetic(S, Ab, S, n_states=300, K=2000)
    m = np.stack([np.nanmean(x[..., :1000], -1), np.nanmean(x[..., 1000:], -1)], -1)
    Q = A.core(m, legal)
    picks = np.array([[0] * 300, [2] * 300])   # S-best and A-best pickers
    t = A.policy_terms(Q, picks)
    reg = t["Reg"].mean(axis=(0, 2))
    assert abs(reg[0]) < 0.01 and abs(reg[1] - 0.3) < 0.01
    # contributions add up to the regret
    for b in ("A", "D"):
        total = t[f"contrib_rev_{b}"] + t[f"contrib_non_{b}"]
        assert np.allclose(total, t["Reg"])
    rev = Q["rev_A"].sum(-1)
    assert np.isclose(t["inS_num_A"][:, 0].sum() / rev.sum(), 1.0)
    assert np.isclose(t["inA_num_A"][:, 1].sum() / rev.sum(), 1.0)


def test_bootstrap_and_holm():
    true = {0: 0.6, 2: 0.4, 5: 0.3}
    x, legal = synthetic(true, {0: 0.3, 2: 0.6, 5: 0.3}, true, n_states=120, R=3)
    Q = quantities(x, legal)
    member = np.zeros((40, 120))
    for s in range(120):
        member[s // 3, s] = 1.0
    boot = A.Boot(member, 3, size=500)
    point, reps = boot.mean(Q["R_A"])
    assert reps.shape == (500,) and np.isclose(point, Q["R_A"].mean())
    picks = np.zeros((4, 120), int)
    t = A.policy_terms(Q, picks)
    p, r = boot.group_mean("g", t["Reg"])
    assert r.shape == (500,) and np.isclose(p, t["Reg"].mean())
    p2, r2 = boot.group_mean("g", t["Reg"])
    assert np.array_equal(r, r2)          # one stream per group name
    h = A.holm({"a": 0.005, "b": 0.02, "c": 0.5}, 0.025)
    assert h["a"]["reject"] and not h["b"]["reject"] and not h["c"]["reject"]
    assert np.isclose(h["a"]["p_holm"], 0.015) and np.isclose(h["b"]["p_holm"], 0.04)


def test_role_pairs_weights():
    S = {0: 0.7, 2: 0.4, 5: 0.2}
    Ab = {0: 0.3, 2: 0.8, 5: 0.2}
    x, legal = synthetic(S, Ab, S, n_states=50, K=2000)
    m = np.stack([np.nanmean(x[..., :1000], -1), np.nanmean(x[..., 1000:], -1)], -1)
    Q = A.core(m, legal)
    pairs = A.role_pairs(Q, "A")
    assert np.isclose(pairs.sum(), Q["rev_A"].sum())
    assert np.isclose(pairs[2, 0], pairs.sum())   # A-best role 2 -> S-best role 0


def test_end_to_end_on_fake_files(tmp_path, monkeypatch):
    """Loader, checks, all estimands and the hypothesis block on fake files."""
    import json
    rng = np.random.default_rng(1)
    roles = [0, 2, 3, 5]
    index = [{"state": s, "game": s // 3, "selector": 0, "role": 0, "round": s % 10,
              "available_roles": roles, "profile": "ppo" if s % 2 else "ava_eps",
              "tercile": s % 3} for s in range(30)]
    folder = tmp_path / "values"
    folder.mkdir()

    def scores(p):
        out = []
        for _ in range(48):
            vp0 = 40 if rng.random() < p else 30
            out.append([[vp0, 0], [35, 1], [33, 2]])
        return out

    for ref in A.C.REFS:
        with open(folder / f"{ref}.jsonl", "w") as f:
            for s in range(30):
                by_role, dig = {}, {}
                for phi in roles:
                    S, Ab = scores(0.5), scores(0.6 if phi == 2 else 0.4)
                    D = S if phi == 3 else (Ab if phi in (0, 2) else scores(0.45))
                    by_role[str(phi)] = {"S": S, "A": Ab, "D1": D}
                    dig[str(phi)] = {"S": "s", "A": "a", "D1": "a" if phi in (0, 2) else "d"}
                f.write(json.dumps({"state": s, "selector": 0, "roles": by_role,
                                    "digests": dig}) + "\n")
    (tmp_path / "index.json").write_text(json.dumps(index))
    choices = {f"{g}_s{k}": [int(rng.choice(roles)) for _ in range(30)]
               for g in ("arch_standard", "arch_selector_only") for k in range(5)}
    (tmp_path / "choices.json").write_text(json.dumps(choices))
    monkeypatch.setattr(A, "bank_paths", lambda bank: (
        tmp_path / "index.json", [(folder, {"S": "S", "A": "A", "D1": "D"})],
        tmp_path / "choices.json"))
    monkeypatch.setattr(A.C, "ROOT", tmp_path)
    res = A.run("confirm", tmp_path / "out.json", replicates=200)
    assert res["checks"]["passed"]
    win = res["scales"]["win"]
    assert set(win["hypotheses"]["holm"]) == {"H1_R_A", "H2_R_D",
                                               "H3_noAOE_minus_standard_Reg_rev_A"}
    assert "arch_selector_only__minus__arch_standard" in win["contrasts"]
    assert res["example_state"] is None or "values_48_rollouts" in res["example_state"]
