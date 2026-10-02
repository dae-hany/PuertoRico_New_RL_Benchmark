#!/usr/bin/env python3
"""Figures of the restructured Results (RESTRUCTURE_PLAN.md §4), in the style
and colors of make_figures.py and make_role_choice.py. Versions of the phase:
standard vermilion, default orange, selector-solo gray.

  fig_measurement   (one column)  Q1: value received by the non-selectors, by role
  fig_role_choice   (two columns) Q3: (a) one state, the role each version selects;
                                  (b) gain and losses with their shares;
                                  (c) rollout-based selectors in whole games
  fig_policy_roles  (two columns) Q4: (a) extra loss of the roles that trained
                                  policies select; (b) role-selection learners and
                                  SP-PPO-0 against each opponent; (c) RS contrasts
  fig_learning      (two columns) Q4: (a) curriculum; (b) five conditions against
                                  two AVAs; (c) N - O and N - R against each opponent
  fig_rftg          (one column)  Race for the Galaxy (placement undecided, U4)
  fig_compute       (one column)  Q5: search budget, without the MCTS-vs-AVA curve
  figS_ladders      (Supplementary) Q2: strength of the ladder steps and Xi_choice
  figS_role_pairs   (Supplementary) Q3: roles that look best only if others are ignored

make_figures.py and make_role_choice.py now produce only the figures that stay
in the Supplementary Material (figS_curves, figS_role_curves).

Usage (preview; FIG_OUT keeps the manuscript figures untouched):
  FIG_OUT=<dir> FIG_PREVIEW=<dir> venv/bin/python figures_tables/make_restructure.py
"""
import json
import os

import numpy as np
from matplotlib.lines import Line2D

import make_figures as F
import make_role_choice as RCF
from make_figures import INK, INK2, GRID, AVA_C, PPO_C, ABL_C, style, save, signed

plt = F.plt
DEF_C = RCF.DEF_C
SMALL = RCF.SMALL
MEAS = RCF.MEAS
RC = RCF.RC
NEW_TRAINING = os.path.join(F.ROOT, "analysis/new_training/summary.json")
LADDER = os.path.join(MEAS, "opponent_ladder/analysis.json")
CHAMPION = os.path.join(MEAS, "opponent_ladder/champion_contrasts.json")
EXTRA = os.path.join(RC, "extra_rev_minus_non.json")

# evaluation opponents (PROTOCOL.md B6 and D), listed from top to bottom: the
# opponents of the role-selection learners, the pair with AVA, the SP-PPO-0
# checkpoints in training order (two copies each), and SP-PPO-0 itself
OPPONENTS = [("AVA2", "two AVAs"), ("O4", "AVA + SP-PPO-0"), ("O1", "two SP-PPO-0, 0.5M"),
             ("O2", "two SP-PPO-0, 1.5M"), ("O3", "two SP-PPO-0, 2.5M"),
             ("F2", "two SP-PPO-0, final")]
OPP_Y = np.arange(len(OPPONENTS))[::-1]


def load(path):
    return json.load(open(path))


def below_legend(ax, handles, ncol=3, y=-0.36):
    ax.legend(handles=handles, fontsize=SMALL, handletextpad=0.3, borderaxespad=0.2,
              labelspacing=0.3, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
              columnspacing=0.9)


def axes_inches(width, height, spans, bottom=0.62, top=0.28):
    """Axes placed by inches: spans is a list of (left margin, plot width), so
    each panel gets room for its own y labels."""
    fig = plt.figure(figsize=(width, height))
    axes, x = [], 0.0
    for margin, w in spans:
        x += margin
        axes.append(fig.add_axes([x / width, bottom / height, w / width,
                                  (height - bottom - top) / height]))
        x += w
    return fig, axes


def opponent_axis(ax, labels=True, shade=False):
    """Evaluation opponents on the y axis, one row each."""
    ax.set_yticks(OPP_Y)
    ax.set_yticklabels([lab for _, lab in OPPONENTS] if labels else [], fontsize=6.3)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(OPPONENTS) - 0.45)
    for yi in OPP_Y[:-1]:
        ax.axhline(yi - 0.5, color=GRID, linewidth=0.5, zorder=0)
    if shade:
        ax.axhspan(OPP_Y[0] - 0.5, OPP_Y[0] + 0.5, color=GRID, alpha=0.45, zorder=0, linewidth=0)


# ── Fig. 2: Q1 ──────────────────────────────────────────────────────────────

def fig_measurement():
    fig, ax = plt.subplots(1, 1, figsize=(F.SINGLE, 1.75))
    F.draw_xi_roles(ax, letter="a")
    ax.set_title(r"Value received by the non-selectors, $\varepsilon$-AVA reference", loc="left")
    save(fig, "fig_measurement")


# ── Fig. 3: Q3 ──────────────────────────────────────────────────────────────

VERSIONS = [("A", "selector alone (A)", ABL_C, "s", 0.22),
            ("D", "others at the default (D)", DEF_C, "D", 0.0),
            ("S", "all players act (S)", PPO_C, "o", -0.22)]


def draw_example(ax, d, letter):
    ex = d["example_state"]
    vals = ex["values_48_rollouts"]
    roles = [r for r in RCF.ROLE_ORDER if r in vals][::-1]
    y = np.arange(len(roles))
    best = {}
    for b, lab, c, mk, off in VERSIONS:
        v = np.array([vals[r][b] for r in roles])
        best[b] = int(np.argmax(v))
        filled = b == "S"
        ax.scatter(v, y + off, s=17, marker=mk, facecolor=c if filled else "white", edgecolor=c,
                   linewidth=1.0, zorder=3, label=lab)
        # the role that this version selects carries a dark ring
        ax.scatter([v[best[b]]], [y[best[b]] + off], s=58, marker="o", facecolor="none",
                   edgecolor=INK, linewidth=0.8, zorder=4)
    for yi in y:
        ax.axhline(yi - 0.5, color=GRID, linewidth=0.5, zorder=0)
    # labels on the row of the role they name
    lab_x = 0.735
    ax.text(lab_x, y[best["A"]] + 0.12, "selected alone\nand at the default", fontsize=SMALL,
            color=INK, va="center", ha="left", linespacing=0.95)
    ax.text(lab_x, y[best["S"]], "selected when\nall players act", fontsize=SMALL, color=INK,
            va="center", ha="left", linespacing=0.95)
    ax.set_yticks(y)
    ax.set_yticklabels(roles)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(roles) - 0.45)
    ax.set_xlim(0.25, 1.0)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_xlabel("selector's win probability")
    ax.set_title(f"({letter}) One state, round {ex['round'] + 1}", loc="left")
    handles = [Line2D([], [], marker=mk, linestyle="none", markersize=4,
                      markerfacecolor=c if b == "S" else "white", markeredgecolor=c, label=lab)
               for b, lab, c, mk, _ in VERSIONS]
    handles.append(Line2D([], [], marker="o", linestyle="none", markersize=6.5,
                          markerfacecolor="none", markeredgecolor=INK, label="selected role"))
    below_legend(ax, handles, ncol=2)
    style(ax, grid_axis="x")


def draw_losses(ax, conf, e4, letter):
    w, we = conf["scales"]["win"], e4["scales"]["win"]
    ru = w["R_U"]["estimate"]
    rows = [("R_U", "gain of the best\nrole over a\nrandom role", INK),
            ("R_D", "loss when selecting\nwith others at\nthe default", DEF_C),
            ("R_A", "loss when selecting\nas if alone", ABL_C)]
    y = np.arange(len(rows))[::-1]
    for yi, (k, _, c) in zip(y, rows):
        for d, off, filled in ((we, 0.17, False), (w, -0.13, True)):
            e = d[k]
            lo, hi = e["ci95"]
            ax.plot([lo, hi], [yi + off, yi + off], color=c, linewidth=1.0)
            ax.scatter([e["estimate"]], [yi + off], s=18, facecolor=c if filled else "white",
                       edgecolor=c, linewidth=1.0, zorder=3)
        e = w[k]
        sym = "$R_{" + k[2] + "}$"
        txt = (f"{sym} = {e['estimate']:.3f}" if k == "R_U"
               else f"{sym} = {e['estimate']:.3f}, {100 * e['estimate'] / ru:.0f}% of $R_U$")
        ax.text(e["ci95"][1] + 0.004, yi - 0.13, txt, fontsize=SMALL, color=INK, va="center", ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab, _ in rows], fontsize=6.3, linespacing=0.95)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xlim(0, 0.215)
    ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.set_xlabel("win probability per role selection")
    ax.set_title(f"({letter}) Gain and losses of role selection", loc="left")
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=4, markerfacecolor=INK2,
                      markeredgecolor=INK2, label="confirmatory bank"),
               Line2D([], [], marker="o", linestyle="none", markersize=4, markerfacecolor="white",
                      markeredgecolor=INK2, label="exploratory bank")]
    below_legend(ax, handles, ncol=2)
    style(ax, grid_axis="x")


def draw_selector(ax, d, letter):
    # short labels with the letters of Fig. 1, so that neighbouring labels do not touch
    order = [("S", "all act\n(S)", PPO_C), ("D1", "default\n(D)", DEF_C),
             ("A", "alone\n(A)", ABL_C)]
    for x, (b, lab, c) in enumerate(order):
        e = d["branches"][b]["win"]
        lo, hi = e["ci95"]
        ax.bar(x, e["estimate"], width=0.55, color=c, edgecolor="white", zorder=2)
        ax.plot([x, x], [lo, hi], color=INK, linewidth=0.9, zorder=3)
        ax.text(x + 0.31, e["estimate"], f"{e['estimate']:.2f}", ha="left", va="center",
                fontsize=SMALL, color=INK)
    ax.axhline(1 / 3, color=INK2, linestyle=":", linewidth=0.8, zorder=1)
    ax.text(len(order) - 0.12, 1 / 3 + 0.015, "parity (1/3)", ha="right", va="bottom",
            fontsize=SMALL, color=INK2)
    ax.set_xticks(range(len(order)))
    ax.set_xlim(-0.5, len(order) - 0.1)
    ax.set_xticklabels([lab for _, lab, _ in order], fontsize=6.0, linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("phase version used to select", fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("win rate against\ntwo SP-PPO-0")
    ax.set_title(f"({letter}) Selecting by rollouts", loc="left")
    style(ax)


def fig_role_choice():
    conf, e4 = load(f"{RC}/confirm.json"), load(f"{RC}/e4.json")
    sel = load(RCF.SEL)
    fig, axes = plt.subplots(1, 3, figsize=(F.DOUBLE, 1.95),
                             gridspec_kw={"width_ratios": [1.25, 1.2, 0.8], "wspace": 0.62})
    draw_example(axes[0], conf, "a")
    draw_losses(axes[1], conf, e4, "b")
    draw_selector(axes[2], sel, "c")
    save(fig, "fig_role_choice")


# ── Fig. 4: Q4, role selections of trained policies ─────────────────────────

GROUPS = [("arch_selector_only__minus__arch_standard", "no-AOE\n(curriculum)", ABL_C),
          ("new_selector_only__minus__new_standard", "A", ABL_C),
          ("new_nonselector_default__minus__new_standard", "N", PPO_C),
          ("new_ownphase_default__minus__new_standard", "O", PPO_C),
          ("new_random_phase__minus__new_standard", "R", PPO_C),
          ("ava_greedy__minus__arch_standard", "AVA", AVA_C)]


def draw_policies(ax, conf, extra, letter):
    con = conf["scales"]["win"]["contrasts"]
    y = np.arange(len(GROUPS))[::-1]
    for yi, (k, lab, c) in zip(y, GROUPS):
        for key, off, filled in (("Reg_rev_A", 0.15, True), ("Reg_non_A", -0.15, False)):
            e = con[k][key]
            lo, hi = e["ci95"]
            ax.plot([lo, hi], [yi + off, yi + off], color=c, linewidth=1.0)
            ax.scatter([e["estimate"]], [yi + off], s=18, facecolor=c if filled else "white",
                       edgecolor=c, linewidth=1.0, zorder=3)
    dd = extra["contrasts"]["arch_selector_only__minus__arch_standard__A"]["rev_minus_non"]
    ax.text(0.0435, y[0] - 0.02, f"reversal $-$ other\n{dd['estimate']:.3f}\n[{dd['ci95'][0]:.3f}, {dd['ci95'][1]:.3f}]",
            fontsize=5.9, color=INK, va="center", ha="left", linespacing=0.95)
    ax.axvline(0, color=INK2, linewidth=0.6, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab, _ in GROUPS], fontsize=6.3, linespacing=0.95)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(GROUPS) - 0.45)
    ax.set_xlim(-0.012, 0.062)
    ax.set_xticks([0, 0.02, 0.04])
    ax.set_xlabel("extra loss of the selected role over\npolicies trained in the standard game")
    ax.set_title(f"({letter}) Trained policies", loc="left")
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=4, color=INK2,
                      label="states with a reversal"),
               Line2D([], [], marker="o", linestyle="none", markersize=4, markerfacecolor="white",
                      markeredgecolor=INK2, label="other states")]
    below_legend(ax, handles, ncol=2, y=-0.47)
    style(ax, grid_axis="x")


RS_CONDS = [("rs_S", "RS-S", "o", PPO_C, True), ("rs_Rnd", "RS-Rnd", "^", PPO_C, False),
            ("rs_D", "RS-D", "D", DEF_C, True)]


def draw_rs_levels(ax, rs, letter):
    for yi, (opp, _) in zip(OPP_Y, OPPONENTS):
        g = rs["groups"][opp]
        vals = [g[c]["win"]["estimate"] for c, *_ in RS_CONDS]
        ax.plot([min(vals), max(vals)], [yi, yi], color=GRID, linewidth=2.2, zorder=1,
                solid_capstyle="round")
        for j, (c, lab, mk, col, filled) in enumerate(RS_CONDS):
            ax.scatter([g[c]["win"]["estimate"]], [yi + (1 - j) * 0.17], s=13, marker=mk,
                       facecolor=col if filled else "white", edgecolor=col, linewidth=0.9, zorder=3)
        ax.plot([g["ref_sppo0"]["win"]["estimate"]] * 2, [yi - 0.32, yi + 0.32], color=INK,
                linewidth=1.3, zorder=4)
    ax.axvline(1 / 3, color=INK2, linestyle=":", linewidth=0.8, zorder=1)
    opponent_axis(ax, labels=True, shade=True)
    ax.text(0.5, OPP_Y[0] + 0.5, "opponents of training", fontsize=5.6, color=INK2,
            ha="center", va="bottom")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("win rate")
    ax.set_title(f"({letter}) Role-selection learners", loc="left")
    handles = [Line2D([], [], marker=mk, linestyle="none", markersize=4,
                      markerfacecolor=col if filled else "white", markeredgecolor=col, label=lab)
               for _, lab, mk, col, filled in RS_CONDS]
    handles.append(Line2D([], [], color=INK, linewidth=1.3, label="SP-PPO-0 itself"))
    below_legend(ax, handles, ncol=2, y=-0.30)
    style(ax, grid_axis="x")


def draw_rs_contrasts(ax, rs, letter):
    series = [("rs_S__minus__rs_D", "RS-S $-$ RS-D", PPO_C, True, 0.13),
              ("rs_Rnd__minus__rs_D", "RS-Rnd $-$ RS-D", PPO_C, False, -0.13)]
    for yi, (opp, _) in zip(OPP_Y, OPPONENTS):
        for k, lab, col, filled, off in series:
            e = rs["contrasts"][opp][k]["win"]
            lo, hi = e["ci95"]
            ax.plot([lo, hi], [yi + off, yi + off], color=col, linewidth=1.0, zorder=2)
            ax.scatter([e["estimate"]], [yi + off], s=16, marker="o" if filled else "^",
                       facecolor=col if filled else "white", edgecolor=col, linewidth=0.9, zorder=3)
    ax.axvline(0, color=INK2, linewidth=0.6, zorder=1)
    opponent_axis(ax, labels=False, shade=True)
    ax.set_xlabel("difference in win rate")
    ax.set_title(f"({letter}) Contrasts of the learners", loc="left")
    handles = [Line2D([], [], marker="o" if f else "^", linestyle="none", markersize=4,
                      markerfacecolor=col if f else "white", markeredgecolor=col, label=lab)
               for _, lab, col, f, _ in series]
    below_legend(ax, handles, ncol=1, y=-0.30)
    style(ax, grid_axis="x")


def fig_policy_roles():
    conf, extra, rs = load(f"{RC}/confirm.json"), load(EXTRA), load(RCF.RS)
    fig, axes = axes_inches(F.DOUBLE, 2.1, [(0.78, 1.55), (1.12, 1.5), (0.25, 1.45)],
                            bottom=0.78)
    draw_policies(axes[0], conf, extra, "a")
    draw_rs_levels(axes[1], rs, "b")
    draw_rs_contrasts(axes[2], rs, "c")
    save(fig, "fig_policy_roles")


# ── Fig. 5: Q4, training interventions ──────────────────────────────────────

def order_contrasts():
    nt, lad, ch = load(NEW_TRAINING), load(LADDER), load(CHAMPION)
    out = {}
    for name, key_nt, key in (("N-O", "N-O", "new_nonselector_default__minus__new_ownphase_default"),
                              ("N-R", "N-R", "new_nonselector_default__minus__new_random_phase")):
        rows = []
        for opp, _ in OPPONENTS:
            if opp == "AVA2":
                c = nt["contrasts_intact"][key_nt]
                rows.append((c["diff"], *c["ci95"]))
            elif opp == "F2":
                e = ch["contrasts"][key]["win"]
                rows.append((e["estimate"], *e["ci95"]))
            else:
                e = lad["contrasts"][opp][key]["win"]
                rows.append((e["estimate"], *e["ci95"]))
        out[name] = rows
    return out


def draw_order(ax, letter):
    data = order_contrasts()
    series = [("N-O", "N $-$ O", "s", 0.13), ("N-R", "N $-$ R", "^", -0.13)]
    for name, lab, mk, off in series:
        for yi, (est, lo, hi) in zip(OPP_Y, data[name]):
            ax.plot([lo, hi], [yi + off, yi + off], color=PPO_C, linewidth=1.0, zorder=2)
            ax.scatter([est], [yi + off], s=16, marker=mk, facecolor="white" if mk == "^" else PPO_C,
                       edgecolor=PPO_C, linewidth=0.9, zorder=3)
    ax.axvline(0, color=INK2, linewidth=0.6, zorder=1)
    opponent_axis(ax, labels=True, shade=False)
    # ticks on both sides of zero: the contrasts against two AVAs are negative
    ax.set_xlim(-0.5, 0.56)
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    ax.set_xticklabels(["$-0.4$", "$-0.2$", "0", "0.2", "0.4"])
    ax.set_xlabel("difference in win rate")
    ax.set_title(f"({letter}) N against O and R", loc="left")
    handles = [Line2D([], [], marker=mk, linestyle="none", markersize=4,
                      markerfacecolor="white" if mk == "^" else PPO_C, markeredgecolor=PPO_C, label=lab)
               for _, lab, mk, _ in series]
    ax.legend(handles=handles, fontsize=SMALL, loc="upper right", handletextpad=0.3,
              borderaxespad=0.2, labelspacing=0.3)
    style(ax, grid_axis="x")


def fig_learning():
    fig, axes = axes_inches(F.DOUBLE, 1.95, [(0.42, 1.5), (0.14, 2.3), (1.06, 1.35)],
                            bottom=0.62)
    F.draw_curriculum(axes[0], letter="a")
    F.draw_training(axes[1], letter="b", ylabel=False)
    draw_order(axes[2], "c")
    save(fig, "fig_learning")


def fig_rftg():
    fig, ax = plt.subplots(1, 1, figsize=(F.SINGLE * 0.62, 1.85))
    F.draw_rftg(ax, letter="a")
    ax.set_title("Race for the Galaxy", loc="left")
    save(fig, "fig_rftg")


# ── Fig. 6: Q5 ──────────────────────────────────────────────────────────────

def fig_compute():
    """As make_figures.fig_compute, but panel (a) shows only the match of
    SP-PPO-0 against MCTS and AVA, and names the 0.5 line."""
    cells = F.e1_cells()
    xs = sorted(cells)
    wr = [cells[s][0] for s in xs]
    ci = [F.wilson(round(cells[s][0] * cells[s][1]), cells[s][1]) for s in xs]
    fig, axes = plt.subplots(2, 1, figsize=(F.SINGLE, 2.3))
    F.draw_frontier(axes, letters=("a", "b"))
    ax = axes[0]
    ax.cla()
    ax.errorbar(xs, wr, yerr=[[w - c[0] for w, c in zip(wr, ci)], [c[1] - w for w, c in zip(wr, ci)]],
                color=PPO_C, linewidth=1.3, marker="o", markersize=4, capsize=1.8, elinewidth=0.7,
                zorder=3)
    ax.axhline(0.5, color=INK2, linewidth=0.6, linestyle="--")
    ax.text(42, 0.515, "preregistered reversal\ncriterion (0.5)", fontsize=6.2, color=INK2,
            ha="left", va="bottom", linespacing=0.95)
    ax.axhline(1 / 3, color=INK2, linewidth=0.6, linestyle=":")
    ax.text(42, 1 / 3 - 0.02, "parity (1/3)", fontsize=6.2, color=INK2, ha="left", va="top")
    reg = [b for b in xs if b <= 800]
    k, c0 = np.polyfit(np.log2(reg), [cells[b][0] for b in reg], 1)
    cross = 2 ** ((0.5 - c0) / k)
    ax.plot([cross], [0.5], marker="|", markersize=6, color=INK2, zorder=4)
    ax.annotate(f"fit crosses 0.5\nnear {10 * round(cross / 10):.0f} simulations", xy=(cross, 0.5),
                xytext=(1150, 0.70), fontsize=6.2, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
    ax.set_xscale("log")
    ax.set_xlim(38, 4600)
    ax.set_xticks(xs)
    ax.set_xticklabels(xs)
    ax.minorticks_off()
    ax.set_xlabel("MCTS simulations per move")
    ax.set_ylabel("win rate of SP-PPO-0\nagainst MCTS + AVA")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) Win rate against search budget", loc="left")
    style(ax)
    fig.subplots_adjust(hspace=0.85)
    fig.align_ylabels(axes)
    save(fig, "fig_compute")


# ── Supplementary figures moved out of the main paper ───────────────────────

NUMBERS = os.path.join(F.ROOT, "analysis/paper_numbers/summary.json")


def figS_ladders():
    steps = load(NUMBERS)["ladder_steps_vs_2ava"]
    fig, axes = plt.subplots(2, 2, figsize=(F.DOUBLE * 0.78, 3.1),
                             gridspec_kw={"height_ratios": [0.75, 1], "hspace": 0.35, "wspace": 0.12})
    for ax, keys, xs, color, title in (
            (axes[0, 0], ["mcts50", "mcts100", "mcts300", "mcts800"], [50, 100, 300, 800], F.MCTS_C,
             "(a) Search ladder: strength"),
            (axes[0, 1], ["ppo_00507904", "ppo_01507328", "ppo_02506752", "ppo_final"],
             [0.51, 1.51, 2.51, 5.01], PPO_C, "(b) Training ladder: strength")):
        w = [steps[k]["win_rate"] for k in keys]
        n = [steps[k]["games"] for k in keys]
        ci = [F.wilson(round(a * b), b) for a, b in zip(w, n)]
        ax.errorbar(xs, w, yerr=[[a - c[0] for a, c in zip(w, ci)], [c[1] - a for a, c in zip(w, ci)]],
                    color=color, linewidth=1.3, marker="o", markersize=4, capsize=1.8, elinewidth=0.7)
        ax.axhline(1 / 3, color=INK2, linewidth=0.6, linestyle=":")
        ax.set_ylim(0, 1.05)
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        style(ax)
    F.draw_ladders(axes[1], letters=("c", "d"))
    for top, bottom in zip(axes[0], axes[1]):
        top.set_xlim(bottom.get_xlim())
        top.set_xticks(bottom.get_xticks())
        top.set_xticklabels([])
        top.minorticks_off()
    axes[0, 0].text(48, 1 / 3 + 0.02, "parity (1/3)", fontsize=6.5, color=INK2, va="bottom")
    axes[0, 0].set_ylabel("win rate against\ntwo AVAs")
    axes[0, 1].tick_params(labelleft=False)
    axes[1, 0].set_title("(c) Search ladder: $\\Xi^{\\mathrm{choice}}$", loc="left")
    axes[1, 1].set_title("(d) Training ladder: $\\Xi^{\\mathrm{choice}}$", loc="left")
    fig.align_ylabels(axes[:, 0])
    save(fig, "figS_ladders")


def figS_role_pairs():
    """Roles best under A (or D) but not under S, as a share of state-halves
    (confirmatory bank, all reference policies); labels follow Fig. 3."""
    w = load(f"{RC}/confirm.json")["scales"]["win"]
    roles = RCF.ROLE_ORDER[::-1]
    y = np.arange(len(roles))
    fig, ax = plt.subplots(1, 1, figsize=(F.SINGLE * 0.95, 1.95))
    for b, c, off, lab in (("A", ABL_C, 0.18, "selector alone (A)"),
                           ("D", DEF_C, -0.18, "others at the default (D)")):
        m = np.array(w[f"role_pairs_{b}"]["fraction_of_state_folds"])
        vals = [m.sum(1)[RCF.ROLE_ORDER.index(r)] for r in roles]
        ax.barh(y + off, vals, height=0.34, color=c, label=lab, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(roles)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of states in which the role looks best\nin this version but not when all players act")
    ax.legend(fontsize=SMALL, loc="lower right", handletextpad=0.4, borderaxespad=0.2)
    style(ax, grid_axis="x")
    save(fig, "figS_role_pairs")


if __name__ == "__main__":
    fig_measurement()
    fig_role_choice()
    fig_policy_roles()
    fig_learning()
    fig_rftg()
    fig_compute()
    figS_ladders()
    figS_role_pairs()
