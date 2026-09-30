"""Summarize how the AOE ablation changes game length and scores.

Unit of analysis: the deck (env_seed). With three copies of one deterministic
policy, the six seatings of a deck replay the same game, so each deck counts
once. Reports mean and a 95% bootstrap CI over decks (B = 10,000, seed 0).
"""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))

CONDS = ["ava3_std", "ava3_abl", "ppo3_std_s0", "ppo3_abl_s0"]
rng = np.random.default_rng(0)

def boot(x, B=10000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

out = {}
for c in CONDS:
    rows = [json.loads(l) for l in open(glob.glob(f"{HERE}/{c}/games_*.jsonl")[0])]
    head = rows[0]; games = [r for r in rows if r.get("type") != "header"]
    by_deck = {}
    for g in games:
        by_deck.setdefault(g["env_seed"], []).append(g)
    # check that the six seatings of a deck are identical games
    identical = sum(1 for gs in by_deck.values()
                    if len({(g["ep_steps"], tuple(sorted(g["total_vp_seat"]))) for g in gs}) == 1)
    per = []
    for seed, gs in sorted(by_deck.items()):
        g = gs[0]
        vp = g["total_vp_seat"]
        rounds = len(g["episode_metrics"]["role_selections_by_round"])
        per.append(dict(steps=g["ep_steps"], rounds=rounds, win_vp=max(vp), mean_vp=float(np.mean(vp))))
    res = {"env_mode": head["env_mode"], "commit": head["commit"], "n_games": len(games),
           "n_decks": len(per), "decks_with_identical_seatings": identical}
    for k in ["steps", "rounds", "win_vp", "mean_vp"]:
        m, ci = boot([p[k] for p in per]); res[k] = {"mean": round(m, 2), "ci95": [round(v, 2) for v in ci]}
    res["rounds_min_max"] = [min(p["rounds"] for p in per), max(p["rounds"] for p in per)]
    out[c] = res
json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
for c, r in out.items():
    print(f"{c:12s} decks={r['n_decks']} identical={r['decks_with_identical_seatings']} "
          f"steps={r['steps']['mean']} {r['steps']['ci95']} rounds={r['rounds']['mean']} {r['rounds']['ci95']} "
          f"range={r['rounds_min_max']} winVP={r['win_vp']['mean']} {r['win_vp']['ci95']} meanVP={r['mean_vp']['mean']}")
