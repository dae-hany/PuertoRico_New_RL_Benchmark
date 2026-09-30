import json, sys, collections
import numpy as np
from scipy.stats import wilcoxon
ROLES = ["Settler", "Mayor", "Builder", "Craftsman", "Trader", "Captain"]
def stats(path):
    d = json.load(open(path)); rows = d["rows"]; o = {}
    for scale in ("vp", "win"):
        vals = np.array([v for r in rows for v in r[f"xi_total_{scale}"]])
        g = collections.defaultdict(list)
        for r in rows: g[r["game"]].extend(r[f"xi_total_{scale}"])
        m = np.array([np.mean(v) for v in g.values()])
        o[scale] = (vals.mean(), vals.std(ddof=1) / np.sqrt(len(vals)), wilcoxon(m, alternative="greater").pvalue, int((m > 0).sum()), len(m))
    o["choice_vp"] = np.mean([v for r in rows for v in r["xi_choice_vp"]])
    o["sel_win"] = np.mean([r["xi_total_win_sel"] for r in rows])
    o["role_vp"] = {ro: np.mean([v for r in rows if r["role"] == ro for v in r["xi_total_vp"]]) for ro in ROLES}
    return o
print(f"{'run':38s} {'Xi_tot VP (SE)':17s} {'p_VP':>8s} {'+cl':>5s} {'Xi_tot win (SE)':19s} {'p_win':>8s} {'Xi_ch VP':>8s} {'sel win':>8s} | per-role Xi_tot VP " + " ".join(r[:4] for r in ROLES))
for label, path in zip(sys.argv[1::2], sys.argv[2::2]):
    o = stats(path); v, w = o["vp"], o["win"]
    print(f"{label:38s} {v[0]:+.3f} ({v[1]:.3f})   {v[2]:8.1e} {v[3]:2d}/{v[4]} {w[0]:+.4f} ({w[1]:.4f})   {w[2]:8.1e} {o['choice_vp']:+8.3f} {o['sel_win']:+8.4f} | " + " ".join(f"{o['role_vp'][r]:+.2f}" for r in ROLES))
