"""Training-side statistics and secondary outcomes of the training-condition
experiment (read-only), for §VII-C.

Training logs: results/training_conditions/train/<cond>_s<k>/training_log.csv
(one row per PPO update; replaced_* and stored_* are counts within the update,
games_total is cumulative, mean_rounds is the mean over the update's games).
Secondary outcomes: VP margin against two greedy AVAs (eval_final), and intact
win rate (ties count as wins) against two copies of the archived SP-PPO-0 (eval_champion).
Output: training_stats.json next to this file.
"""
import csv, json, os
import numpy as np
E = "results/training_conditions"
HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = {"S": "standard", "A": "selector_only", "N": "nonselector_default",
         "O": "ownphase_default", "R": "random_phase"}


def train_stats(cond, s):
    rows = list(csv.DictReader(open(f"{E}/train/{cond}_s{s}/training_log.csv")))
    g = np.array([float(r["games_total"]) for r in rows])
    dg = np.diff(np.concatenate([[0.0], g]))
    rounds = np.array([float(r["mean_rounds"]) for r in rows])
    rep_own = sum(float(r["replaced_own_phase"]) for r in rows)
    rep_oth = sum(float(r["replaced_other_phase"]) for r in rows)
    st_oth = sum(float(r["stored_other_phase"]) for r in rows)
    st_own = sum(float(r["stored_own_phase"]) for r in rows)
    st_role = sum(float(r["stored_role_selection"]) for r in rows)
    G = g[-1]
    return {"games": G, "rounds_per_game": float((rounds * dg).sum() / dg.sum()),
            "replaced_per_game": (rep_own + rep_oth) / G,
            "replaced_other_per_game": rep_oth / G, "replaced_own_per_game": rep_own / G,
            "stored_per_game": (st_oth + st_own + st_role) / G,
            "stored_other_phase_share": st_oth / (st_oth + st_own + st_role)}


def eval_mean(prefix, cond, s, profile, key):
    d = json.load(open(f"{E}/{prefix}/new_{cond}_s{s}__{profile}__intact_d1.json"))
    v = [r[key] for r in d["rows"] if r[key] is not None]
    return float(np.mean(v)), len(d["rows"])


out = {}
for k, c in CONDS.items():
    ts = [train_stats(c, s) for s in range(5)]
    agg = {f: round(float(np.mean([t[f] for t in ts])), 3) for f in ts[0]}
    agg["games"] = round(agg["games"])
    vp = [eval_mean("eval_final", c, s, "ava", "vp_margin")[0] for s in range(5)]
    ch = [eval_mean("eval_champion", c, s, "champion", "win") for s in range(5)]
    agg["vp_margin_vs_ava"] = round(float(np.mean(vp)), 2)
    agg["win_rate_vs_sp_ppo_0"] = round(float(np.mean([x[0] for x in ch])), 3)
    agg["win_rate_vs_sp_ppo_0_seeds"] = [round(x[0], 3) for x in ch]
    agg["games_vs_sp_ppo_0_per_policy"] = ch[0][1]
    out[c] = agg
json.dump(out, open(os.path.join(HERE, "training_stats.json"), "w"), indent=1)
for c, a in out.items():
    print(c, a)
