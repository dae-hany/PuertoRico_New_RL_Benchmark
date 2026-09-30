"""Lesion with control replacements for the archived policies (Q3, exploratory).

Inputs (read-only): results/training_conditions/eval_final/
arch_{standard,selector_only}_s<k>__ava__<mode>.json: the archived stage-3
policies (standard-trained and AOE-ablation-trained, five seeds each), greedy,
against two greedy AVAs, 128 decks x 6 seatings. Modes replace the policy's own
decisions, at evaluation only, by the default action: in other players' phases
(nonselector, d0 = the lesion of the 1st revision, d1 = Mayor placement kept),
in its own phases (own_phase, d1), or in each phase with probability 2/3
(random_phase). Win rate: ties count as wins. The interaction (lesion effect of
the standard arm minus that of the ablation arm) is tested with Welch's t over
the five independent runs per arm (as in ../lesion_reanalysis).
"""
import json, os
import numpy as np
from scipy import stats
E = "results/training_conditions/eval_final"
HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ["intact_d1", "nonselector_d0", "nonselector_d1", "own_phase_d1",
         "random_phase_d0", "random_phase_d1"]


def rate(arm, s, mode):
    d = json.load(open(f"{E}/arch_{arm}_s{s}__ava__{mode}.json"))
    return float(np.mean([r["win"] for r in d["rows"]])), len(d["rows"])


out = {"per_seed": {}, "mean": {}, "deficit": {}, "interaction": {}}
v = {}
for arm in ("standard", "selector_only"):
    for m in MODES:
        x = [rate(arm, s, m) for s in range(5)]
        v[(arm, m)] = np.array([a for a, _ in x])
        out["per_seed"][f"{arm}:{m}"] = [round(a, 3) for a, _ in x]
        out["mean"][f"{arm}:{m}"] = round(float(v[(arm, m)].mean()), 3)
        out["n_games"] = x[0][1]
for m in MODES:
    out["deficit"][m] = round(float(v[("standard", m)].mean() - v[("selector_only", m)].mean()), 3)
    if m == "intact_d1":
        continue
    a = v[("standard", "intact_d1")] - v[("standard", m)]
    b = v[("selector_only", "intact_d1")] - v[("selector_only", m)]
    t, p = stats.ttest_ind(a, b, equal_var=False)
    out["interaction"][m] = {"estimate": round(float(a.mean() - b.mean()), 3),
                             "welch_t": round(float(t), 2), "welch_p": float(p)}
json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
