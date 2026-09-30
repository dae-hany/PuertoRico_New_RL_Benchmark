"""Behavioral signature of standard-trained vs no-AOE policies (full game), for §VII-C.

Games: each policy (5 seeds per arm, stage 3) against two AVAs in the standard
game (eval_common_ava). Per distinct game (duplicate seatings dropped, see
DEVIATIONS D1), the PPO player's Goods produced, Doubloons earned, and
Large Violet Building bonus VP, averaged over games and then over seeds.
Descriptive only.
"""
import glob, json, os
import numpy as np
R = "results/rerun_20260804"; HERE = os.path.dirname(os.path.abspath(__file__))

def seed_means(path):
    rows = [json.loads(l) for l in open(path)]
    seen, acc = set(), {"goods_produced": [], "doubloons_earned": [], "bonus_vp": [], "rounds": []}
    for g in rows:
        if g.get("type") == "header": continue
        seat = g["seating"].index(0); key = (g["env_seed"], seat)
        if key in seen: continue
        seen.add(key)
        ps = g["episode_metrics"]["player_stats"][f"player_{seat}"]
        for k in ("goods_produced", "doubloons_earned", "bonus_vp"): acc[k].append(ps[k])
        acc["rounds"].append(len(g["episode_metrics"]["role_selections_by_round"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}, len(seen)

out = {}
for arm in ("std", "abl"):
    per = [seed_means(sorted(glob.glob(f"{R}/{arm}_sp_full_s{s}/eval_common_ava/games_*.jsonl"))[-1]) for s in range(5)]
    out[arm] = {k: round(float(np.mean([p[0][k] for p in per])), 2) for k in per[0][0]}
    out[arm]["seed_values"] = {k: [round(p[0][k], 2) for p in per] for k in per[0][0]}
    out[arm]["distinct_games_per_seed"] = [p[1] for p in per]
json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
print(json.dumps({a: {k: v for k, v in out[a].items() if k != "seed_values"} for a in out}, indent=1))
