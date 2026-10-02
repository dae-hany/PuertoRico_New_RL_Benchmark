#!/usr/bin/env python3
"""Numbers of the role-choice results, read from the analysis files and
formatted for the manuscript. Every number that the result paragraphs quote
comes from here, so the text cannot drift from the files.

    python3 rc_numbers.py            # print the table of numbers
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEAS = ROOT / "experiments/role_selection"
RC = MEAS / "role_choice/results/analysis"
NAMES = ["Settler", "Mayor", "Builder", "Craftsman", "Trader", "Captain"]


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def m(x, places=3, sign=False):
    """Number in LaTeX math with a real minus sign."""
    s = f"{x:+.{places}f}" if sign else f"{x:.{places}f}"
    if float(s) == 0 and x != 0:
        return m(x, places + 1, sign)
    return "$" + s.replace("-", "-") + "$"


def ci(e, places=3, sign=False):
    lo, hi = e["ci95"]
    s = lambda v: (f"{v:+.{places}f}" if sign else f"{v:.{places}f}")
    return f"$[{s(lo)}, {s(hi)}]$"


def pct(x):
    return f"{100 * x:.0f}\\%"


def pval(p):
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"


def numbers():
    conf, e4 = load(RC / "confirm.json"), load(RC / "e4.json")
    main = conf if conf is not None else e4
    N = {"bank_main": "confirmatory" if conf is not None else "exploratory (PREVIEW)"}
    w = main["scales"]["win"]
    we = e4["scales"]["win"]
    for k in ("R_U", "R_A", "R_D"):
        N[k] = m(w[k]["estimate"])
        N[k + "_ci"] = ci(w[k])
        N[k + "_e4"] = m(we[k]["estimate"])
    N["RA_share"] = pct(w["R_A_over_R_U"]["estimate"])
    N["RD_share"] = pct(w["R_D_over_R_U"]["estimate"])
    if "hypotheses" in w:
        h = w["hypotheses"]["holm"]
        N["p_H1"] = pval(h["H1_R_A"]["p_holm"])
        N["p_H2"] = pval(h["H2_R_D"]["p_holm"])
        N["p_H3"] = pval(h["H3_noAOE_minus_standard_Reg_rev_A"]["p_holm"])
        N["rej"] = {k: v["reject"] for k, v in h.items()}
        N["informative"] = w["hypotheses"]["informative_R_U_lower_bound_positive"]
    for b in ("A", "D"):
        N[f"Prev_{b}"] = pct(w[f"P_rev_{b}"]["estimate"])
        N[f"Prev_rel_{b}"] = pct(w[f"P_rev_{b}_among_relevant"]["estimate"])
        N[f"stable_{b}"] = pct(w[f"stable_{b}"]["estimate"])
        N[f"cond_{b}"] = m(w[f"cond_loss_{b}"]["estimate"])
        N[f"Delta_{b}"] = m(w[f"Delta_{b}"]["estimate"], 2)
        N[f"noMayor_R_{b}"] = m(w["without_Mayor"][f"R_{b}"]["estimate"])
        pairs = w[f"role_pairs_{b}"]["fraction_of_state_folds"]
        rows = sorted(((sum(r), NAMES[i]) for i, r in enumerate(pairs)), reverse=True)
        N[f"top_roles_{b}"] = [(name, round(v, 3)) for v, name in rows[:3]]
    N["noise"] = pct(w["noise_floor"]["estimate"])
    N["relevant"] = pct(w["decision_relevant"]["estimate"])
    refs = w["subgroups"]["by_reference"]
    N["RA_ref_range"] = (m(min(v["R_A"]["estimate"] for v in refs.values())),
                         m(max(v["R_A"]["estimate"] for v in refs.values())))
    N["RD_ref_range"] = (m(min(v["R_D"]["estimate"] for v in refs.values())),
                         m(max(v["R_D"]["estimate"] for v in refs.values())))
    N["RA_ref_lower_min"] = min(v["R_A"]["ci95"][0] for v in refs.values())
    N["RD_ref_lower_min"] = min(v["R_D"]["ci95"][0] for v in refs.values())
    ex = main.get("example_state")
    if ex:
        vals = ex["values_48_rollouts"]
        ra = max(vals, key=lambda r: vals[r]["A"])
        rs = max(vals, key=lambda r: vals[r]["S"])
        N["ex"] = {"round": ex["round"] + 1, "role_alone": ra, "role_all": rs,
                   "alone_A": m(vals[ra]["A"], 2), "alone_S": m(vals[ra]["S"], 2),
                   "all_A": m(vals[rs]["A"], 2), "all_S": m(vals[rs]["S"], 2)}
    # policies
    pol, con = w["policies"], w["contrasts"]
    N["Reg_std"] = m(pol["arch_standard"]["Reg"]["estimate"])
    N["Reg_std_other"] = m(w["arch_standard_other_seed_references"]["Reg"]["estimate"])
    N["realized_std"] = pct(1 - pol["arch_standard"]["Reg"]["estimate"] / w["R_U"]["estimate"])
    c = con["arch_selector_only__minus__arch_standard"]
    N["d_noAOE"], N["d_noAOE_ci"] = m(c["Reg"]["estimate"]), ci(c["Reg"])
    N["d_noAOE_rev"], N["d_noAOE_rev_ci"] = m(c["Reg_rev_A"]["estimate"]), ci(c["Reg_rev_A"])
    N["d_noAOE_non"], N["d_noAOE_non_ci"] = m(c["Reg_non_A"]["estimate"]), ci(c["Reg_non_A"])
    N["contrib_noAOE_rev"] = pct(c["contribution_rev_A"]["estimate"] / c["Reg"]["estimate"])
    N["share_rev_A"] = pct(w["P_rev_A"]["estimate"])
    for g, key in (("arch_selector_only", "noAOE"), ("arch_standard", "std"),
                   ("new_nonselector_default", "N"), ("new_standard", "S")):
        N[f"choose_alone_{key}"] = pct(pol[g]["choose_A_best_in_rev_A"]["estimate"])
        N[f"choose_all_{key}"] = pct(pol[g]["choose_S_best_in_rev_A"]["estimate"])
        N[f"chooseD_def_{key}"] = pct(pol[g]["choose_D_best_in_rev_D"]["estimate"])
        N[f"chooseD_all_{key}"] = pct(pol[g]["choose_S_best_in_rev_D"]["estimate"])
    cA = con["new_selector_only__minus__new_standard"]
    N["d_A_rev"], N["d_A_non"] = m(cA["Reg_rev_A"]["estimate"]), m(cA["Reg_non_A"]["estimate"])
    cN = con["new_nonselector_default__minus__new_standard"]
    N["d_N"], N["d_N_revD"], N["d_N_revD_ci"] = m(cN["Reg"]["estimate"]), m(cN["Reg_rev_D"]["estimate"]), ci(cN["Reg_rev_D"])
    N["d_N_nonD"], N["d_N_revA"], N["d_N_nonA"] = m(cN["Reg_non_D"]["estimate"]), m(cN["Reg_rev_A"]["estimate"]), m(cN["Reg_non_A"]["estimate"])
    N["d_O"] = m(con["new_ownphase_default__minus__new_standard"]["Reg"]["estimate"])
    N["d_R"] = m(con["new_random_phase__minus__new_standard"]["Reg"]["estimate"])
    N["d_AVA"], N["d_AVA_ci"] = m(con["ava_greedy__minus__arch_standard"]["Reg"]["estimate"]), ci(con["ava_greedy__minus__arch_standard"]["Reg"])
    # learning curves
    curves = {}
    for g, e in pol.items():
        mm = re.match(r"ckpt__(.+)__(\w+)$", g)
        if mm:
            curves.setdefault(mm.group(1), {})[mm.group(2)] = e["Reg"]["estimate"]
    if "standard" in curves:
        N["curve_S"] = (m(curves["standard"]["00507904"]), m(curves["standard"]["final"]))
        others = [curves[c][s] for c in ("selector_only", "nonselector_default", "ownphase_default", "random_phase")
                  for s in ("final",)]
        firsts = [curves[c]["00507904"] for c in ("selector_only", "nonselector_default", "ownphase_default", "random_phase")]
        N["curve_others_final"] = (m(min(others)), m(max(others)))
        N["curve_others_first"] = (m(min(firsts)), m(max(firsts)))
        steps = sorted(curves["standard"])
        N["S_lowest_all"] = all(curves["standard"][s] < min(curves[c][s] for c in ("selector_only", "nonselector_default", "ownphase_default", "random_phase"))
                                for s in steps)
    return N


if __name__ == "__main__":
    for k, v in numbers().items():
        print(f"{k:22s} {v}")


# ── match evaluations (intermediate opponents, RS learners, rollout selectors) ──

def wr(e, places=3):
    return f"${e['estimate']:.{places}f}$"


def match_numbers():
    M = {}
    lad = load(MEAS / "opponent_ladder/analysis.json")
    if lad:
        g, c = lad["groups"], lad["contrasts"]
        M["lad"] = {o: {k: wr(v["win"]) for k, v in g[o].items()} for o in g}
        M["lad_raw"] = {o: {k: v["win"]["estimate"] for k, v in g[o].items()} for o in g}
        M["lad_c"] = {o: {k: v["win"] for k, v in c[o].items()} for o in c}
    rs = load(MEAS / "rs_training/analysis.json")
    if rs:
        M["rs"] = rs
    sel = load(MEAS / "rollout_selector/analysis.json")
    if sel:
        M["sel"] = sel
    return M
