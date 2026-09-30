"""Pairs each game played with the engine after the University fix (fixed/)
with the same deck and seating played before it (prefix/), and counts the games
whose final VP or winners differ, and the change in each agent's win rate
(ties count as wins). Distinct games only: swapped copies of a deterministic
agent replay the same game (DEVIATIONS.md D1). Output: summary.json."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = ["sppo0_ava2_std", "noaoe_ava2_std", "noaoe_ava2_abl", "cross_abl"]


def load(v, c):
    out = {}
    for f in glob.glob(f"{HERE}/{v}/{c}/games_*.jsonl"):
        for line in open(f):
            d = json.loads(line)
            if d.get("type") == "game":
                out[(d["env_seed"], tuple(d["seating"]))] = d
    return out


res = {}
for c in CELLS:
    a, b = load("fixed", c), load("prefix", c)
    assert a.keys() == b.keys() and len(a) == 996, (c, len(a), len(b))
    seen, n, vp_diff, win_diff = set(), 0, 0, 0
    wins = {"fixed": {}, "prefix": {}}
    for k in sorted(a):
        ga, gb = a[k], b[k]
        key = (ga["env_seed"], tuple(ga["agents_by_seat"]), tuple(ga["total_vp_seat"]), ga["ep_steps"],
               tuple(gb["total_vp_seat"]), gb["ep_steps"])
        if key in seen:
            continue
        seen.add(key); n += 1
        vp_diff += ga["total_vp_seat"] != gb["total_vp_seat"]
        win_diff += sorted(ga["winners_seat"]) != sorted(gb["winners_seat"])
        for v, g in (("fixed", ga), ("prefix", gb)):
            for s, tok in enumerate(g["agents_by_seat"]):
                w = wins[v].setdefault(tok, [0, 0]); w[1] += 1; w[0] += s in g["winners_seat"]
    res[c] = {"distinct_games": n, "games_vp_differs": vp_diff, "games_winner_differs": win_diff,
              "win_rate_fixed": {t: round(w[0] / w[1], 4) for t, w in wins["fixed"].items()},
              "win_rate_prefix": {t: round(w[0] / w[1], 4) for t, w in wins["prefix"].items()}}
json.dump(res, open(f"{HERE}/summary.json", "w"), indent=1)
for c, r in res.items():
    print(c, r)
