#!/usr/bin/env python3
"""Figure of the role-choice analysis (§VII-C and §VII-F), in the style of
make_figures.py. Versions of the phase: standard vermilion (as the standard
game), selector-solo gray (as the AOE ablation), default orange (#E69F00,
validated against both for color-vision deficiency, labelled directly).
Policies keep their colors: trained in the standard game vermilion, in the
AOE ablation gray, AVA blue.

  fig_role_choice
    (a) one state of the confirmatory bank: the selector's win probability
        for each legal role, played alone and by all players
    (b) gain from selecting well and losses of the default and selector-solo
        choices, both banks
    (c) roles that look best when the other players are ignored but are not
        best when they act
    (d) loss of the roles that trained policies select, relative to the
        policies trained in the standard game, in reversal states and outside
    (e) training role selection alone: win rate of the learners
    (f) rollout-based selectors: win rate in whole games

Usage: venv/bin/python figures_tables/make_role_choice.py
"""
import json
import os

import numpy as np

import make_figures as F
from make_figures import INK, INK2, AVA_C, PPO_C, ABL_C, style, save

plt = F.plt
DEF_C = "#E69F00"
MEAS = os.path.join(F.ROOT, "experiments/role_selection")
RC = os.path.join(MEAS, "role_choice/results/analysis")
RS = os.path.join(MEAS, "rs_training/analysis.json")
SEL = os.path.join(MEAS, "rollout_selector/analysis.json")
ROLE_ORDER = ["Settler", "Mayor", "Builder", "Craftsman", "Trader", "Captain"]
SMALL = 6.3


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def legend(ax, **kw):
    """Legend below the axis label, so that it never covers a mark."""
    kw.pop("loc", None)
    ax.legend(fontsize=SMALL, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3,
              loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, columnspacing=1.0, **kw)


def draw_example(ax, d, letter):
    ex = d["example_state"]
    roles = [r for r in ROLE_ORDER if r in ex["values_48_rollouts"]][::-1]
    y = np.arange(len(roles))
    alone = np.array([ex["values_48_rollouts"][r]["A"] for r in roles])
    full = np.array([ex["values_48_rollouts"][r]["S"] for r in roles])
    for yi, a, s in zip(y, alone, full):
        ax.plot([a, s], [yi, yi], color=GRIDLINE, linewidth=1.0, zorder=1)
    ax.scatter(alone, y, s=20, facecolor="white", edgecolor=ABL_C, linewidth=1.1, zorder=2,
               marker="s", label="selector alone")
    ax.scatter(full, y, s=20, color=PPO_C, zorder=3, label="all players act")
    ia, i_s = int(np.argmax(alone)), int(np.argmax(full))
    ax.annotate("best alone", xy=(alone[ia], y[ia]), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=SMALL, color=INK2)
    ax.annotate("best when all act", xy=(full[i_s], y[i_s]), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=SMALL, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(roles)
    ax.set_ylim(-0.6, len(roles) - 0.2)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xlabel("selector's win probability")
    ax.set_title(f"({letter}) One state, round {ex['round'] + 1}", loc="left")
    legend(ax, loc="lower left")
    style(ax, grid_axis="x")


GRIDLINE = "#c9c8c3"


def draw_losses(ax, banks, letter):
    rows = [("R_U", "gain from\nselecting well", INK), ("R_D", "loss, ignoring\ntheir decisions", DEF_C),
            ("R_A", "loss, ignoring\nall they gain", ABL_C)]
    y = np.arange(len(rows))[::-1]
    present = [(name, d) for name, d in banks if d is not None]
    offs = [0.0] if len(present) == 1 else [0.14, -0.14]
    for (name, d), off in zip(present, offs):
        fill_open = name == "exploratory"
        w = d["scales"]["win"]
        for yi, (k, _, c) in zip(y, rows):
            e = w[k]
            lo, hi = e["ci95"]
            ax.plot([lo, hi], [yi + off, yi + off], color=c, linewidth=1.0)
            ax.scatter([e["estimate"]], [yi + off], s=18, facecolor="white" if fill_open else c,
                       edgecolor=c, linewidth=1.0, zorder=3)
    for name, d in present:
        ax.scatter([], [], s=18, facecolor="white" if name == "exploratory" else INK2,
                   edgecolor=INK2, label=f"{name} bank")
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab, _ in rows], fontsize=6.8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, None)
    ax.set_xlabel("win probability per role selection")
    ax.set_title(f"({letter}) Value of the role choice", loc="left")
    legend(ax, loc="lower right")
    style(ax, grid_axis="x")


def draw_pairs(ax, d, letter):
    w = d["scales"]["win"]
    roles = ROLE_ORDER[::-1]
    y = np.arange(len(roles))
    for b, c, off, lab in (("A", ABL_C, 0.18, "ignoring all they gain"),
                           ("D", DEF_C, -0.18, "ignoring their decisions")):
        m = np.array(w[f"role_pairs_{b}"]["fraction_of_state_folds"])
        rows = m.sum(1)                       # best under b, not best under S
        vals = [rows[ROLE_ORDER.index(r)] for r in roles]
        ax.barh(y + off, vals, height=0.34, color=c, label=lab, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(roles)
    ax.set_xlabel("share of states")
    ax.set_title(f"({letter}) Best only if others are ignored", loc="left")
    legend(ax, loc="lower right")
    style(ax, grid_axis="x")


CONTRASTS = [("arch_selector_only__minus__arch_standard", "no-AOE", ABL_C),
             ("new_selector_only__minus__new_standard", "A", ABL_C),
             ("new_nonselector_default__minus__new_standard", "N", PPO_C),
             ("new_ownphase_default__minus__new_standard", "O", PPO_C),
             ("new_random_phase__minus__new_standard", "R", PPO_C),
             ("ava_greedy__minus__arch_standard", "AVA", AVA_C)]


def draw_policies(ax, d, letter):
    con = d["scales"]["win"]["contrasts"]
    items = [c for c in CONTRASTS if c[0] in con][::-1]
    y = np.arange(len(items))
    for yi, (k, _, c) in zip(y, items):
        for key, off, filled in (("Reg_rev_A", 0.15, True), ("Reg_non_A", -0.15, False)):
            e = con[k][key]
            lo, hi = e["ci95"]
            ax.plot([lo, hi], [yi + off, yi + off], color=c, linewidth=1.0)
            ax.scatter([e["estimate"]], [yi + off], s=18, facecolor=c if filled else "white",
                       edgecolor=c, linewidth=1.0, zorder=3)
    ax.scatter([], [], s=18, color=INK2, label="reversal states")
    ax.scatter([], [], s=18, facecolor="white", edgecolor=INK2, label="other states")
    ax.axvline(0, color=INK2, linewidth=0.6, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab, _ in items])
    ax.set_ylim(-0.6, len(items) - 0.3)
    ax.set_xlabel("extra loss over the standard policies")
    ax.set_title(f"({letter}) Trained policies", loc="left")
    legend(ax, loc="lower right")
    style(ax, grid_axis="x")


def draw_rs(ax, d, letter):
    conds = [("rs_S", "RS-S"), ("rs_Rnd", "RS-Rnd"), ("rs_D", "RS-D")]
    opps = [(d["primary_opponents"], "two AVAs", "o"), ("F2", "two SP-PPO-0", "s")]
    for j, (opp, lab, mk) in enumerate(opps):
        if opp not in d["groups"]:
            continue
        for x, (g, _) in enumerate(conds):
            seeds = [v["win"] for k, v in d["policies"][opp].items() if k.startswith(g + "_s")]
            xs = x + (j - 0.5) * 0.36
            ax.scatter(np.full(len(seeds), xs) + np.linspace(-0.07, 0.07, len(seeds)), seeds,
                       s=6, color=PPO_C, alpha=0.55, linewidth=0, marker=mk)
            m = d["groups"][opp][g]["win"]["estimate"]
            ax.plot([xs - 0.13, xs + 0.13], [m, m], color=PPO_C, linewidth=1.6)
        ax.annotate(lab, xy=(len(conds) - 1 + (j - 0.5) * 0.36, d["groups"][opp]["rs_D"]["win"]["estimate"]),
                    xytext=(8, 0), textcoords="offset points", fontsize=SMALL, color=INK2, va="center")
    ax.axhline(1 / 3, color=INK2, linestyle=":", linewidth=0.8)
    ax.annotate("parity (1/3)", xy=(-0.55, 1 / 3), xytext=(0, 2), textcoords="offset points",
                ha="left", va="bottom", fontsize=SMALL, color=INK2)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([lab for _, lab in conds])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(conds) + 0.45)
    ax.set_ylim(0, 1)
    ax.set_ylabel("win rate")
    ax.set_title(f"({letter}) Role selection trained alone", loc="left")
    style(ax)


def draw_selector(ax, d, letter):
    order = [("S", "all players\nact", PPO_C), ("D1", "their\ndecisions\nignored", DEF_C),
             ("A", "all they\ngain\nignored", ABL_C)]
    for x, (b, lab, c) in enumerate(order):
        if b not in d["branches"]:
            continue
        e = d["branches"][b]["win"]
        lo, hi = e["ci95"]
        ax.bar(x, e["estimate"], width=0.55, color=c, edgecolor="white")
        ax.plot([x, x], [lo, hi], color=INK, linewidth=0.9)
        ax.annotate(f"{e['estimate']:.2f}", xy=(x + 0.3, e["estimate"]), xytext=(0, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=SMALL, color=INK)
    ax.axhline(1 / 3, color=INK2, linestyle=":", linewidth=0.8)
    ax.annotate("parity (1/3)", xy=(len(order) - 0.45, 1 / 3), xytext=(0, 2), textcoords="offset points",
                ha="right", va="bottom", fontsize=SMALL, color=INK2)
    ax.set_xticks(range(len(order)))
    ax.set_xlim(-0.5, len(order) - 0.2)
    ax.set_xticklabels([lab for _, lab, _ in order], fontsize=6.3)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("win rate against two SP-PPO-0")
    ax.set_title(f"({letter}) Roles selected by rollouts", loc="left")
    style(ax)


def fig_role_choice():
    conf, e4 = load(f"{RC}/confirm.json"), load(f"{RC}/e4.json")
    main = conf if conf is not None else e4
    rs, sel = load(RS), load(SEL)
    fig, axes = plt.subplots(2, 3, figsize=(F.DOUBLE, 4.3),
                             gridspec_kw={"hspace": 0.95, "wspace": 0.62})
    if main.get("example_state"):
        draw_example(axes[0, 0], main, "a")
    else:
        axes[0, 0].set_axis_off()
    draw_losses(axes[0, 1], [("exploratory", e4), ("confirmatory", conf)], "b")
    draw_pairs(axes[0, 2], main, "c")
    draw_policies(axes[1, 0], main, "d")
    if rs is not None:
        draw_rs(axes[1, 1], rs, "e")
    else:
        axes[1, 1].set_axis_off()
    if sel is not None:
        draw_selector(axes[1, 2], sel, "f")
    else:
        axes[1, 2].set_axis_off()
    save(fig, "fig_role_choice")


CURVE_CONDS = [("standard", "S", PPO_C, "o"), ("ownphase_default", "O", PPO_C, "s"),
               ("random_phase", "R", PPO_C, "^"), ("nonselector_default", "N", PPO_C, "D"),
               ("selector_only", "A", ABL_C, "v")]


def figS_role_curves():
    """Supplementary figure: loss of the selected role over training (confirmatory bank)."""
    d = load(f"{RC}/confirm.json") or load(f"{RC}/e4.json")
    pol = d["scales"]["win"]["policies"]
    fig, axes = plt.subplots(1, 2, figsize=(F.DOUBLE * 0.82, 1.9), sharey=False)
    for ax, key, title in ((axes[0], "Reg", "(a) All states"),
                           (axes[1], "Reg_rev_A", "(b) States with a selector-solo reversal")):
        for cond, lab, c, mk in CURVE_CONDS:
            pts = []
            for g, e in pol.items():
                if g.startswith(f"ckpt__{cond}__") and not g.endswith("__final"):
                    step = int(g.rsplit("__", 1)[1]) / 1e6
                    pts.append((step, e[key]["estimate"], *e[key]["ci95"]))
            pts.sort()
            x = [p[0] for p in pts]
            ax.plot(x, [p[1] for p in pts], color=c, marker=mk, markersize=3.2, linewidth=1.0,
                    markerfacecolor="white" if lab != "S" else c, label=lab)
        ax.set_xlabel("training transitions (millions)")
        ax.set_title(title, loc="left")
        style(ax)
    axes[0].set_ylabel("loss of the selected role")
    axes[1].legend(fontsize=SMALL, ncol=5, loc="upper right", handlelength=1.6, columnspacing=0.8,
                   handletextpad=0.3)
    fig.subplots_adjust(wspace=0.3)
    save(fig, "figS_role_curves")


if __name__ == "__main__":
    # Figures 3 and 4 of the main paper come from make_restructure.py
    # (2026-10-02), which reuses the panels defined here.
    figS_role_curves()
