"""Re-analysis of the two strength ladders (A3-S rev4) for the 2nd revision.

Reuses the committed estimator in analyze_xi_rev4.py (source-game cluster
bootstrap, B = 10,000, seed 11) and adds three checks raised by the
2026-09-16 audit (IR-I01, SU-I11):
  1. per-reference slopes with raw and Holm-adjusted p (family of two);
  2. the difference between the two references' slopes, with games resampled
     jointly (both references share one state bank and one CRN stream);
  3. ladder B without its top rung, which is the SP-PPO-0 reference itself.
Output: summary.json next to this file.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "analysis"))
from analyze_xi_rev4 import load_rungs, cluster_bootstrap_slope, PPO_STEPS, B_BOOT

HERE = os.path.dirname(os.path.abspath(__file__))
A_KEYS = ["mcts50", "mcts100", "mcts300", "mcts800"]
A_X = [50, 100, 300, 800]
CK = ("ckpt_00507904", "ckpt_01507328", "ckpt_02506752", "ckpt_final")
B_KEYS = [f"ppo_std_sp_full_s0_{c}" for c in CK]
B_X = [PPO_STEPS[c] for c in CK]


def slopes(rungs, keys, xs, field, rng):
    lx = {k: v for k, v in zip(keys, np.log2(np.array(xs, float)))}
    y = {k: rungs[k][field] for k in keys}
    b, lo, hi, p, _ = cluster_bootstrap_slope(lx, y, rungs[keys[0]]["games"], rng)
    return dict(beta=b, lo=lo, hi=hi, p=p)


def diff(weak, strong, keys, xs, field, rng):
    """slope(strong) - slope(weak), games resampled jointly."""
    games = weak[keys[0]]["games"]
    assert np.array_equal(games, strong[keys[0]]["games"])
    lx = np.log2(np.array(xs, float))
    ow = np.stack([weak[k][field] for k in keys]); os_ = np.stack([strong[k][field] for k in keys])
    uniq = np.unique(games); idx = {g: np.where(games == g)[0] for g in uniq}
    def d(cols):
        return np.polyfit(lx, os_[:, cols].mean(1), 1)[0] - np.polyfit(lx, ow[:, cols].mean(1), 1)[0]
    point = d(np.arange(ow.shape[1]))
    draws = np.empty(B_BOOT)
    for b in range(B_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        draws[b] = d(np.concatenate([idx[g] for g in pick]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = max(2 * min((draws <= 0).mean(), (draws >= 0).mean()), 1.0 / B_BOOT)
    return dict(diff=point, lo=lo, hi=hi, p=p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - r))); adj[i] = run
    return adj


def main():
    weak = load_rungs("results/xi_ladder_rev4")          # AVA-greedy reference (registered)
    strong = load_rungs("results/xi_ladder_rev4_ppoyard")  # SP-PPO-0 reference (added after results)
    out = {"B": B_BOOT, "seed": 11, "field": "Xi_choice (VP per phase)"}
    for name, rungs in (("ava_reference", weak), ("sp_ppo_0_reference", strong)):
        rng = np.random.default_rng(11)   # same stream as the committed script
        A = slopes(rungs, A_KEYS, A_X, "choice", rng)
        B = slopes(rungs, B_KEYS, B_X, "choice", rng)
        adj = holm([A["p"], B["p"]])
        A["p_holm"], B["p_holm"] = adj
        levels = {k: float(rungs[k]["choice"].mean()) for k in A_KEYS + B_KEYS}
        out[name] = {"ladder_A": A, "ladder_B": B, "rung_means": levels}
    rng = np.random.default_rng(11)
    out["difference_strong_minus_weak"] = {
        "ladder_A": diff(weak, strong, A_KEYS, A_X, "choice", rng),
        "ladder_B": diff(weak, strong, B_KEYS, B_X, "choice", rng)}
    rng = np.random.default_rng(11)
    out["ladder_B_without_top_rung"] = {
        "sp_ppo_0_reference": slopes(strong, B_KEYS[:3], B_X[:3], "choice", rng),
        "ava_reference": slopes(weak, B_KEYS[:3], B_X[:3], "choice", rng)}
    json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
