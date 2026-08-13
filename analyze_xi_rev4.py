#!/usr/bin/env python3
"""
A3-S rev4 analysis — the two preregistered slopes and their guards.

Primary (Holm over a family of 2):
  beta_A : Xi_choice (VP/phase) regressed on log2(MCTS simulations)
  beta_B : Xi_choice (VP/phase) regressed on log2(PPO training steps)
Inference is a source-game cluster bootstrap: whole games are resampled with
replacement and every rung is re-read on the resampled games, which preserves
the paired structure (all rungs share one state bank and one CRN stream).

Secondary/descriptive: per-rung levels, role decomposition, the Craftsman
placebo gate, the abl-champion residual, and — when anchor evaluations are
present — the two ladders' slopes on a common strength axis.

Usage: venv/bin/python analyze_xi_rev4.py [--dir results/xi_ladder_rev4]
"""
import argparse
import glob
import json
import os
import numpy as np

# ckpt basename → training steps (from the run's own step counter)
PPO_STEPS = {"ckpt_00507904": 507_904, "ckpt_01507328": 1_507_328,
             "ckpt_02506752": 2_506_752, "ckpt_final": 5_013_504}
B_BOOT = 10_000


def load_rungs(d):
    """slug → {x, games, choice, total, rows}; latest file per slug wins."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "xi_rung_*.json"))):
        r = json.load(open(f))
        slug = r.get("rung_slug") or r["rung"]
        rows = r["rows"]
        out[slug] = {
            "rung": r["rung"], "n_states": len(rows), "file": os.path.basename(f),
            "games": np.array([x["game"] for x in rows]),
            "choice": np.array([np.mean(x["xi_choice_vp"]) for x in rows]),
            "total": np.array([np.mean(x["xi_total_vp"]) for x in rows]),
            "choice_win": np.array([np.mean(x["xi_choice_win"]) for x in rows]),
            "roles": np.array([x["role"] for x in rows]),
            "placebo": r["summary"]["craftsman_choice_placebo_max_abs"],
        }
    return out


def cluster_bootstrap_slope(x_by_rung, y_by_rung, games, rng):
    """
    OLS slope of y on x pooled over rungs, with games resampled as clusters.
    Every rung contributes the same states, so a resampled game carries its
    states through all rungs at once — the pairing survives the resample.
    """
    uniq = np.unique(games)
    idx_of = {g: np.where(games == g)[0] for g in uniq}
    xs = np.array([x_by_rung[k] for k in x_by_rung])          # (R,)
    obs = np.stack([y_by_rung[k] for k in x_by_rung])         # (R, n_states)

    def slope(cols):
        # mean per rung over the selected states, then OLS across rungs
        ym = obs[:, cols].mean(axis=1)
        return np.polyfit(xs, ym, 1)[0]

    point = slope(np.arange(obs.shape[1]))
    draws = np.empty(B_BOOT)
    for b in range(B_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        cols = np.concatenate([idx_of[g] for g in pick])
        draws[b] = slope(cols)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return point, lo, hi, max(p, 1.0 / B_BOOT), draws


def ladder_report(name, rungs, keys, xs, key_label, rng):
    print(f"\n{'='*72}\n{name}\n{'='*72}")
    missing = [k for k in keys if k not in rungs]
    if missing:
        print(f"  [skipped] rungs not yet on disk: {missing}")
        return None
    print(f"  {'rung':>34} {key_label:>10} {'Xi_choice':>10} {'SE':>7} "
          f"{'Xi_total':>9} {'placebo':>8}")
    for k, x in zip(keys, xs):
        r = rungs[k]
        se = r["choice"].std(ddof=1) / np.sqrt(len(r["choice"]))
        print(f"  {k:>34} {x:>10.3g} {r['choice'].mean():>+10.3f} {se:>7.3f} "
              f"{r['total'].mean():>+9.3f} {str(r['placebo']):>8}")
        if r["placebo"] not in (0, 0.0):
            print("      *** GATE FAIL: Craftsman placebo != 0 → rung invalid ***")

    games = rungs[keys[0]]["games"]
    for k in keys[1:]:
        assert np.array_equal(rungs[k]["games"], games), f"{k}: state bank differs"

    lx = np.log2(np.array(xs, dtype=float))
    xb = {k: v for k, v in zip(keys, lx)}
    res = {}
    for field, tag in (("choice", "Xi_choice"), ("total", "Xi_total")):
        y = {k: rungs[k][field] for k in keys}
        b, lo, hi, p, _ = cluster_bootstrap_slope(xb, y, games, rng)
        res[field] = {"beta": b, "lo": lo, "hi": hi, "p": p}
        star = "  ← CI excludes 0" if lo > 0 or hi < 0 else ""
        print(f"  slope {tag:>9} / doubling = {b:+.4f} VP  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}{star}")

    print("  Xi_choice by role (VP/phase) + per-role slope [exploratory]:")
    roles = sorted(set(rungs[keys[0]]["roles"]))
    print(f"    {'role':>10} " + " ".join(f"{k.split('_')[-1][:9]:>9}" for k in keys)
          + f" {'slope/2x':>10} {'95% CI':>20}")
    res["by_role"] = {}
    for role in roles:
        m = rungs[keys[0]]["roles"] == role
        cells = [f"{rungs[k]['choice'][m].mean():>+9.2f}" for k in keys]
        if rungs[keys[0]]["choice"][m].std() == 0:      # structural zero
            print(f"    {role:>10} " + " ".join(cells) + f" {'(0 by design)':>31}")
            continue
        yb = {k: rungs[k]["choice"][m] for k in keys}
        b, lo, hi, p, _ = cluster_bootstrap_slope(xb, yb, games[m], rng)
        res["by_role"][role] = {"beta": b, "lo": lo, "hi": hi, "p": p}
        mark = " *" if lo > 0 or hi < 0 else ""
        print(f"    {role:>10} " + " ".join(cells)
              + f" {b:>+10.3f} [{lo:+.3f}, {hi:+.3f}]{mark}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/xi_ladder_rev4")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rungs = load_rungs(args.dir)
    print(f"rungs on disk ({len(rungs)}): {sorted(rungs)}")

    a_keys = ["mcts50", "mcts100", "mcts300", "mcts800"]
    a_x = [50, 100, 300, 800]
    b_keys = [f"ppo_std_sp_full_s0_{c}" for c in
              ("ckpt_00507904", "ckpt_01507328", "ckpt_02506752", "ckpt_final")]
    b_x = [PPO_STEPS[c] for c in
           ("ckpt_00507904", "ckpt_01507328", "ckpt_02506752", "ckpt_final")]

    A = ladder_report("LADDER A — search budget (primary endpoint beta_A)",
                      rungs, a_keys, a_x, "sims", rng)
    B = ladder_report("LADDER B — training path (primary endpoint beta_B)",
                      rungs, b_keys, b_x, "steps", rng)

    if A and B:
        print(f"\n{'='*72}\nPRIMARY FAMILY (Holm, m=2)\n{'='*72}")
        fam = sorted([("beta_A", A["choice"]), ("beta_B", B["choice"])],
                     key=lambda t: t[1]["p"])
        for i, (nm, r) in enumerate(fam):
            adj = min(1.0, r["p"] * (2 - i))
            verdict = ("PASS (slope > 0)" if adj < .05 and r["beta"] > 0 else
                       "PASS (slope < 0)" if adj < .05 else "null at alpha=.05")
            print(f"  {nm}: beta={r['beta']:+.4f} p={r['p']:.4f} "
                  f"Holm-adj={adj:.4f} → {verdict}")
        print("\n  Preregistered reading of a null beta_B: if the same "
              "checkpoints\n  gain win rate while Xi_choice does not, the "
              "advisor's caveat is\n  observed — strength improving along a "
              "path that does not harvest\n  the AOE channel any better.")

    # connectors + dissociation witness
    print(f"\n{'='*72}\nCONNECTORS AND DISSOCIATION WITNESS\n{'='*72}")
    for k in ("random", "ava_greedy", "ppo_abl_sp_full_s0_ckpt_final"):
        if k in rungs:
            r = rungs[k]
            se = r["choice"].std(ddof=1) / np.sqrt(len(r["choice"]))
            print(f"  {k:>34}  Xi_choice {r['choice'].mean():+.3f} (SE {se:.3f})"
                  f"   Xi_total {r['total'].mean():+.3f}   placebo {r['placebo']}")

    anc = os.path.join(args.dir, "anchors")
    if os.path.isdir(anc):
        print(f"\n{'='*72}\nCOMMON STRENGTH AXIS (vs 2x AVA-greedy, n=288)\n{'='*72}")
        for d in sorted(glob.glob(os.path.join(anc, "*", "eval_*.json"))):
            r = json.load(open(d))
            wr = r.get("win_rates", r.get("agent_win_rates"))
            print(f"  {os.path.basename(os.path.dirname(d)):>16}: {wr}")


if __name__ == "__main__":
    main()
