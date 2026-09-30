"""Summary of the 2nd-revision training-condition experiment (read-only).

Inputs: results/training_conditions/eval_final/new_*.json
(PROTOCOL.md §5.2: greedy policy vs two greedy AVAs, decks 20261000-20261127 x 6
seatings, default action d1). Primary estimand (§5.4): intact joint win rate
(the indicator I, ties count as wins for every tied player, as in the paper),
differences between training conditions. The split win share h = I/|W| is kept
as a sensitivity column. Bootstrap: seeds resampled within
condition, decks resampled jointly (B = 20,000, seed 20261001).
Output: summary.json next to this file. Nothing is written to the experiment folder.
"""
import glob, json, os
import numpy as np
E = "results/training_conditions/eval_final"
HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = {"S": "standard", "A": "selector_only", "N": "nonselector_default",
         "O": "ownphase_default", "R": "random_phase"}
MODES = ["intact_d1", "nonselector_d1", "own_phase_d1", "random_phase_d1"]

def load(cond, s, mode, key="win"):
    d = json.load(open(f"{E}/new_{cond}_s{s}__ava__{mode}.json"))
    by = {}
    for r in d["rows"]:
        by.setdefault(r["deck_seed"], []).append(r[key] if r[key] is not None else np.nan)
    decks = sorted(by)
    return np.array([np.nanmean(by[k]) for k in decks]), decks, sum(1 for r in d["rows"] if not r["natural_terminal"])

data, unfinished = {}, {}
for k, c in CONDS.items():
    for m in MODES:
        arr = [load(c, s, m) for s in range(5)]
        data[(k, m)] = np.stack([a[0] for a in arr])       # (seeds, decks)
        unfinished[(k, m)] = sum(a[2] for a in arr)
n_decks = data[("S", "intact_d1")].shape[1]
rng = np.random.default_rng(20261001); B = 20000
rng2 = np.random.default_rng(20261002)
pairs = [("S", "N"), ("S", "O"), ("S", "R"), ("S", "A"), ("N", "A"), ("N", "O"), ("N", "R")]
# secondary (PROTOCOL §5.4, mode-wise losses): N evaluated as it was trained, i.e.
# with its decisions in other players' phases replaced by d1
extra = [("S", "intact_d1", "N", "nonselector_d1"), ("N", "nonselector_d1", "A", "intact_d1")]
point = {k: data[(k, "intact_d1")].mean() for k in CONDS}
draws = {p: np.empty(B) for p in pairs}
xdraws = {e: np.empty(B) for e in extra}
for b in range(B):
    dk = rng.integers(0, n_decks, n_decks)
    means = {}
    for k in CONDS:
        sd = rng.integers(0, 5, 5)
        means[k] = data[(k, "intact_d1")][sd][:, dk].mean()
    for p in pairs: draws[p][b] = means[p[0]] - means[p[1]]
    for e in extra:
        (k1, m1, k2, m2) = e
        # separate stream, so the primary contrasts keep the PROTOCOL RNG sequence
        s1, s2 = rng2.integers(0, 5, 5), rng2.integers(0, 5, 5)
        xdraws[e][b] = data[(k1, m1)][s1][:, dk].mean() - data[(k2, m2)][s2][:, dk].mean()
out = {"n_decks": n_decks, "games_per_policy_mode": n_decks * 6,
       "intact_win_rate": {CONDS[k]: {"mean": round(float(point[k]), 3),
                                        "seeds": data[(k, "intact_d1")].mean(1).round(3).tolist()} for k in CONDS},
       "contrasts_intact": {f"{a}-{b}": {"diff": round(float(point[a] - point[b]), 3),
                                          "ci95": [round(float(np.percentile(draws[(a, b)], 2.5)), 3),
                                                   round(float(np.percentile(draws[(a, b)], 97.5)), 3)]} for a, b in pairs},
       "contrasts_as_trained": {f"{a}:{ma}-{b}:{mb}": {"diff": round(float(data[(a, ma)].mean() - data[(b, mb)].mean()), 3),
                                "ci95": [round(float(np.percentile(xdraws[(a, ma, b, mb)], 2.5)), 3),
                                         round(float(np.percentile(xdraws[(a, ma, b, mb)], 97.5)), 3)]} for (a, ma, b, mb) in extra},
       "by_mode_mean": {CONDS[k]: {m: round(float(data[(k, m)].mean()), 3) for m in MODES} for k in CONDS},
       "intact_split_win_share": {CONDS[k]: round(float(np.stack([load(CONDS[k], s, "intact_d1", "win_share")[0] for s in range(5)]).mean()), 3) for k in CONDS},
       "unfinished_games": {f"{CONDS[k]}:{m}": v for (k, m), v in unfinished.items() if v}}
json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
