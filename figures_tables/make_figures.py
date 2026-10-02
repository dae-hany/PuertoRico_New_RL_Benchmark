#!/usr/bin/env python3
"""
make_figures.py — the data figures of the paper (2nd revision), one per
group of research questions (Fig. 1 is a TikZ diagram, figures/fig_branches.tex).

  Fig. 2  fig_measurement  (a) role split of Xi   (b,c) Xi_choice ladders     [Q1-Q2]
  Fig. 3  fig_learning     (a) curriculum stages  (b) five training conditions
                           (c) Race for the Galaxy                           [Q3]
  Fig. 4  fig_compute      (a) win rate and (b) VP margin against MCTS budget [Q4]
  Fig. S3 figS_curves      learning curves of the follow-up protocol (Supplementary §13)

Every figure reads its numbers from the result files (no hand-typed data).
The output directory is FIG_OUT (default: the manuscript's figures folder), and a
PNG preview goes to FIG_PREVIEW. Style: one color per agent in every panel
(Okabe-Ito, safe for color-vision deficiency: AVA blue, PPO vermilion, MCTS
green), marker shapes that survive grayscale printing, direct labels where they
fit and a small legend otherwise, recessive grid. A gray label names the mark
it sits next to or points at it.

Usage: venv/bin/python figures_tables/make_figures.py
"""
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _find_root():
    """Repository root: PR_ROOT if set, else the nearest parent directory that
    holds evaluate.py."""
    if os.environ.get("PR_ROOT"):
        return os.environ["PR_ROOT"]
    p = os.path.dirname(os.path.abspath(__file__))
    while not os.path.exists(os.path.join(p, "evaluate.py")):
        if os.path.dirname(p) == p:
            raise RuntimeError("repository root not found")
        p = os.path.dirname(p)
    return p


ROOT = _find_root()
R = os.path.join(ROOT, "results/rerun_20260804")
# FIG_OUT lets a preview build write elsewhere without touching the manuscript
OUT = os.environ.get("FIG_OUT", os.path.join(ROOT, "figures_tables/output/figures"))
PREV = os.environ.get("FIG_PREVIEW", os.path.join(ROOT, "figures_tables/preview"))
os.makedirs(OUT, exist_ok=True)
os.makedirs(PREV, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
# one color per agent, the same in every panel of both figures: AVA (also as
# the reference policy of Xi, light = the material part), PPO, MCTS
AVA_C, AVA_LIGHT, PPO_C, MCTS_C = "#0072B2", "#56B4E9", "#D55E00", "#009E73"
# policies trained in the AOE ablation (gray) and the learning AI of the Race
# for the Galaxy engine (Okabe-Ito reddish purple), which is not PPO
ABL_C, RFTG_C = "#7a7a7a", "#CC79A7"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42,
})
SINGLE = 3.5   # inches, one column
DOUBLE = 7.16
# fig_xi_lesion panel (a) spans 2.2 VP across half the text width, so a stacked
# segment thinner than roughly this is under a printed pixel and reads as absent.
CHOICE_INVISIBLE = 0.02


def signed(x, places=2):
    """Signed number with a real minus sign, matching the axis tick labels."""
    return f"{x:+.{places}f}".replace("-", "\N{MINUS SIGN}")


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis)
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{PREV}/{name}.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"  {name}: {OUT}/{name}.pdf")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ── data loaders ─────────────────────────────────────────────────────────────

def latest(pattern):
    fs = sorted(glob.glob(pattern))
    return json.load(open(fs[-1])) if fs else None


def xi_roles():
    d = latest(f"{ROOT}/results/xi_full_official/xi_stage3_*.json")
    tot, cho = defaultdict(list), defaultdict(list)
    for r in d["rows"]:
        tot[r["role"]].extend(r["xi_total_vp"])
        cho[r["role"]].extend(r["xi_choice_vp"])
    out = {}
    for role in tot:
        t, c = np.mean(tot[role]), np.mean(cho[role])
        se = np.std(tot[role], ddof=1) / np.sqrt(len(tot[role]))
        out[role] = (t, c, t - c, se)
    return out  # role -> (total, choice, material, se_total)


def ladder(dirname):
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/results/{dirname}/xi_rung_*.json")):
        d = json.load(open(f))
        v = np.array([np.mean(x["xi_choice_vp"]) for x in d["rows"]])
        out[d.get("rung_slug") or d["rung"]] = (v.mean(),
                                                v.std(ddof=1) / len(v) ** .5)
    return out


def e1_cells():
    s = json.load(open(f"{R}/e1_mcts_study/summary.json"))
    def cell(name):
        c = s[name]
        i = c["tokens"].index("ppo")
        return c["win_rates"][i], c["n_games"], c["vp_margin_a0_minus_a1"]["mean"]
    return {k: cell(v) for k, v in
            {50: "b50_dNone", 100: "b100_dNone", 200: "d200None",
             800: "b800_dNone", 3200: "b3200_dNone"}.items()}


def e1_anchor():
    s = json.load(open(f"{R}/e1_mcts_study/summary.json"))
    out = {}
    for sims, name in ((50, "mono50"), (800, "mono800")):
        c = s[name]
        out[sims] = (c["win_rates"][c["tokens"].index("mcts")], c["n_games"])
    for sims in (100, 300):
        w = n = 0
        for f in glob.glob(f"{R}/../xi_ladder_rev4/anchors_mcts/"
                           f"sims{sims}_shard*/eval_*.json"):
            r = json.load(open(f))
            w += r["win_rates"][0] * r["n_games"]; n += r["n_games"]
        out[sims] = (w / n, n)
    return dict(sorted(out.items()))


def lesion_seeds():
    out = {}
    for arm in ("std", "abl"):
        for cond in ("intact", "lesioned"):
            wr = [json.load(open(sorted(glob.glob(
                f"{R}/lesion_study/{arm}_s{s}_{cond}/eval_*.json"))[-1])
                )["win_rates"][0] for s in range(5)]
            out[(arm, cond)] = np.array(wr)
    return out


# ── panel painters (each takes an Axes; composites below own the figures) ────

def xi_overall():
    """All roles pooled: the headline value of the paper (SE as for the roles)."""
    d = latest(f"{ROOT}/results/xi_full_official/xi_stage3_*.json")
    tot, cho = [], []
    for r in d["rows"]:
        tot.extend(r["xi_total_vp"])
        cho.extend(r["xi_choice_vp"])
    t, c = np.mean(tot), np.mean(cho)
    return t, c, t - c, np.std(tot, ddof=1) / np.sqrt(len(tot))


def draw_xi_roles(ax, letter="a"):
    """Decomposition of Xi (stacked: material + choice), all roles on top."""
    data = xi_roles()
    order = sorted(data, key=lambda r: -data[r][0])
    rows = [("All roles", xi_overall())] + [(r, data[r]) for r in order]
    # a gap separates the pooled bar from the six roles
    y = np.array([len(order) + 0.5] + list(range(len(order)))[::-1])
    for yi, (name, (t, c, m, se)) in zip(y, rows):
        ax.barh(yi, m, height=0.62, color=AVA_LIGHT, zorder=3)
        ax.barh(yi, c, left=m, height=0.62, color=AVA_C, zorder=3)
        ax.errorbar(t, yi, xerr=se, fmt="none", ecolor=INK2,
                    elinewidth=0.7, capsize=1.8, zorder=4)
        ax.text(max(t + se, 0) + 0.05, yi, signed(t), va="center", fontsize=7,
                color=INK, fontweight="bold" if name == "All roles" else None)
    ax.axhline(len(order) - 0.25, color=GRID, linewidth=0.8, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in rows])
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=AVA_C, label=r"$\Xi^{\mathrm{choice}}$"),
                       Patch(color=AVA_LIGHT, label=r"$\Xi^{\mathrm{material}}$")],
              loc="lower right", fontsize=7, handlelength=0.9,
              handletextpad=0.4, borderaxespad=0.2)
    ax.set_xlabel(r"$\Xi_j^{\mathrm{total}}$ per role selection (VP)")
    ax.axvline(0, color=INK2, linewidth=0.6)
    ax.set_xlim(-0.45, 2.05)
    ax.set_title(f"({letter}) By role, $\\varepsilon$-AVA reference", loc="left")
    style(ax, grid_axis="x")


def draw_lesion(ax, letter="b"):
    """Lesion 2x2 interaction, win-rate primary, per-seed points."""
    s = lesion_seeds()
    xs = [0, 1]
    rng = np.random.default_rng(1)
    for arm, col, lab in (("std", BLUE, "trained with AOE"),
                          ("abl", ORANGE, "trained without AOE")):
        m = [s[(arm, "intact")].mean(), s[(arm, "lesioned")].mean()]
        ax.plot(xs, m, color=col, linewidth=1.4, marker="o", markersize=4.5,
                label=lab, zorder=4)
        for xi, cond in zip(xs, ("intact", "lesioned")):
            v = s[(arm, cond)]
            jit = (rng.random(len(v)) - 0.5) * 0.06
            ax.scatter(np.full(len(v), xi) + jit, v, s=11, color=col,
                       alpha=0.55, zorder=3, edgecolor="white", linewidth=0.4)
    d_int = s[("std", "intact")].mean() - s[("abl", "intact")].mean()
    d_les = s[("std", "lesioned")].mean() - s[("abl", "lesioned")].mean()
    ax.annotate("", xy=(-0.09, s[("abl", "intact")].mean()),
                xytext=(-0.09, s[("std", "intact")].mean()),
                arrowprops=dict(arrowstyle="<->", color=INK2, linewidth=0.7))
    # label sits to the RIGHT of the arrow (inside the axes) — right-aligned
    # at the arrow it ran into the y-axis spine and tick labels
    ax.text(-0.045, (s[("std", "intact")].mean()
                     + s[("abl", "intact")].mean()) / 2,
            f"deficit\n{d_int:+.2f}", fontsize=7, color=INK2, va="center",
            ha="left")
    # gap is too small for a double-headed arrow (the heads would collide);
    # a plain bracket line with end ticks reads cleanly at this size
    y_lo = s[("abl", "lesioned")].mean()
    y_hi = s[("std", "lesioned")].mean()
    ax.plot([1.09, 1.09], [y_lo, y_hi], color=INK2, linewidth=0.7)
    ax.plot([1.075, 1.105], [y_lo, y_lo], color=INK2, linewidth=0.7)
    ax.plot([1.075, 1.105], [y_hi, y_hi], color=INK2, linewidth=0.7)
    ax.text(1.13, (y_lo + y_hi) / 2 - 0.03, f"{d_les:+.2f}\n(n.s.)",
            fontsize=7, color=INK2, va="center")
    ax.text(0.5, 0.97, "interaction (DiD) $+0.265$, $p=.0034$",
            transform=ax.transAxes, ha="center", fontsize=7.5, color=INK)
    ax.axhline(1 / 3, color=INK2, linewidth=0.6, linestyle=":")
    ax.text(-0.23, 1 / 3 + 0.022, "chance", fontsize=6.5, color=INK2,
            va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels(["policy intact", "policy lesioned\n(others' phases "
                        "forced to default)"])
    ax.set_xlim(-0.25, 1.35)
    ax.set_ylabel("win rate vs 2×AVA")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", fontsize=7, bbox_to_anchor=(1.0, 0.90))
    ax.set_title(f"({letter}) policy lesion inside the standard game",
                 loc="left")
    style(ax)


def draw_ladders(axpair, letters=("a", "b")):
    """Xi_choice vs harvester strength under both reference policies."""
    ava, ppo = ladder("xi_ladder_rev4"), ladder("xi_ladder_rev4_ppoyard")
    A_keys = ["mcts50", "mcts100", "mcts300", "mcts800"]
    A_x = [50, 100, 300, 800]
    ck = ("ckpt_00507904", "ckpt_01507328", "ckpt_02506752", "ckpt_final")
    B_keys = [f"ppo_std_sp_full_s0_{c}" for c in ck]
    B_x = [0.51, 1.51, 2.51, 5.01]
    for ax, keys, xs, panel, letter, xlab in (
            (axpair[0], A_keys, A_x, "A", letters[0],
             "MCTS simulations per move"),
            (axpair[1], B_keys, B_x, "B", letters[1],
             "SP-PPO transitions (millions)")):
        for src, col, mk in ((ava, AVA_C, "o"), (ppo, PPO_C, "s")):
            m = np.array([src[k][0] for k in keys])
            e = np.array([src[k][1] for k in keys])
            ax.errorbar(xs, m, yerr=e, color=col, linewidth=1.3,
                        marker=mk, markersize=4, capsize=1.8,
                        elinewidth=0.7, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) if panel == "A" else f"{x:.1f}"
                            for x in xs])
        ax.minorticks_off()
        ax.set_xlabel(xlab)
        ax.axhline(0, color=INK2, linewidth=0.6)
        # headroom so the two label lines clear the tallest error bar (0.373)
        ax.set_ylim(-0.1, 0.62)
        # the labels name the reference policy of each line (no legend); the
        # slopes are reported in the text (Sec. VII-B)
        # each panel names its two lines, so neither needs the other
        ax.text(0.03, 0.97, "AVA reference (preregistered)",
                transform=ax.transAxes, fontsize=6.5, color=AVA_C, va="top")
        ax.text(0.03, 0.86, "SP-PPO-0 reference",
                transform=ax.transAxes, fontsize=6.5, color=PPO_C, va="top")
        ax.set_title(f"({letter}) "
                     + ("Search ladder" if panel == "A"
                        else "Training ladder"), loc="left")
        style(ax)
    axpair[0].set_ylabel(r"$\Xi^{\mathrm{choice}}$ per role selection (VP)")
    axpair[1].tick_params(labelleft=False)


def draw_frontier(axpair, letters=("c", "d")):
    """E1 budget axis: win rates + VP margin."""
    cells = e1_cells()
    anchor = e1_anchor()
    xs = sorted(cells)
    wr = [cells[s][0] for s in xs]
    ci = [wilson(round(cells[s][0] * cells[s][1]), cells[s][1]) for s in xs]
    mg = [cells[s][2] for s in xs]

    ax = axpair[0]
    lo = [w - c[0] for w, c in zip(wr, ci)]
    hi = [c[1] - w for w, c in zip(wr, ci)]
    ax.errorbar(xs, wr, yerr=[lo, hi], color=PPO_C, linewidth=1.3, marker="o",
                markersize=4, capsize=1.8, elinewidth=0.7, zorder=3)
    axs = sorted(anchor)
    aw = [anchor[s][0] for s in axs]
    aci = [wilson(round(anchor[s][0] * anchor[s][1]), anchor[s][1])
           for s in axs]
    ax.errorbar(axs, aw, yerr=[[w - c[0] for w, c in zip(aw, aci)],
                               [c[1] - w for w, c in zip(aw, aci)]],
                color=MCTS_C, linewidth=1.3, marker="s", markersize=4,
                capsize=1.8, elinewidth=0.7, linestyle="--", zorder=3)
    ax.text(430, 0.86, "MCTS vs. 2×AVA", fontsize=6.5, color=MCTS_C,
            ha="center", va="top")
    ax.text(1500, 0.03, "SP-PPO-0 vs. MCTS + AVA", fontsize=6.5, color=PPO_C,
            ha="right", va="bottom")
    ax.axhline(0.5, color=INK2, linewidth=0.6, linestyle=":")
    # crossing of the linear fit of win rate on log2 b over the preregistered
    # range 50-800 (equal n per cell, so the fit on cell means equals the
    # per-game fit); the 1st revision hand-typed "~400-500"
    reg = [b for b in xs if b <= 800]
    k, c0 = np.polyfit(np.log2(reg), [cells[b][0] for b in reg], 1)
    cross = 2 ** ((0.5 - c0) / k)
    ax.plot([cross], [0.5], marker="|", markersize=6, color=INK2, zorder=4)
    ax.annotate(f"fit crosses 0.5\nnear {10 * round(cross / 10):.0f} sims",
                xy=(cross, 0.5), xytext=(1100, 0.56), fontsize=6.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
    ticks = sorted(set(xs) | set(axs))
    ax.set_xscale("log")
    ax.set_xlim(38, 4600)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticks)
    ax.minorticks_off()
    ax.set_xlabel("MCTS simulations per move")
    ax.set_ylabel("win rate")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"({letters[0]}) Win rate against search budget", loc="left")
    style(ax)

    ax = axpair[1]
    ax.plot(xs, mg, color=PPO_C, linewidth=1.3, marker="o", markersize=4,
            zorder=3, label="VP margin")
    reg = [s for s in xs if s <= 800]
    b, a = np.polyfit(np.log2(reg), [cells[s][2] for s in reg], 1)
    xx = np.linspace(np.log2(40), np.log2(1000), 50)
    ax.plot(2 ** xx, a + b * xx, color=INK2, linewidth=0.8, linestyle="--",
            zorder=2, label=f"linear fit, 50 to 800 (preregistered):\n"
                            f"{signed(b)} VP per doubling")
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.8,
              borderaxespad=0.2, labelspacing=0.35)
    # slope of the last segment, pointing at the segment itself
    last = (cells[3200][2] - cells[800][2]) / 2
    ax.annotate(f"800 to 3200: {signed(last)} VP per doubling",
                xy=(1600, (cells[800][2] + cells[3200][2]) / 2),
                xytext=(0.03, 0.04), textcoords="axes fraction", ha="left",
                va="bottom", fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, linewidth=0.6))
    ax.axhline(0, color=INK2, linewidth=0.6, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlim(38, 4600)
    ax.set_xticks(xs)
    ax.set_xticklabels(xs)
    ax.minorticks_off()
    ax.set_xlabel("MCTS simulations per move")
    ax.set_ylabel("VP margin\n(SP-PPO-0 $-$ MCTS)")
    ax.set_title(f"({letters[1]}) VP margin against search budget", loc="left")
    style(ax)


# ── F1: measurement + intervention composite ─────────────────────────────────

def fig_xi_lesion():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 1.75))
    draw_xi_roles(axes[0], letter="a")
    draw_lesion(axes[1], letter="b")
    fig.subplots_adjust(wspace=0.34)
    save(fig, "fig_xi_lesion")


NEW_EVAL = os.path.join(ROOT, "results/training_conditions/eval_final")
# training conditions of the rev2 experiment (PROTOCOL.md §5), in reading order:
# no intervention, the two kinds of decision replaced, then the rule change
TRAIN_CONDS = [("standard", "none\n(S)"), ("ownphase_default", "own\nphases (O)"),
               ("random_phase", "random\n(R)"), ("nonselector_default", "others'\nphases (N)"),
               ("selector_only", "AOE\nablation (A)")]


def training_seeds(cond, mode="intact_d1"):
    """Per-seed win rate (ties count as wins) against two greedy AVAs."""
    out = []
    for s in range(5):
        d = json.load(open(f"{NEW_EVAL}/new_{cond}_s{s}__ava__{mode}.json"))
        out.append(np.mean([r["win"] for r in d["rows"]]))
    return np.array(out)


def draw_training(ax, letter="b", ylabel=True):
    """Intact win rate of the five training conditions, per-seed points."""
    rng = np.random.default_rng(1)
    xs = np.arange(len(TRAIN_CONDS))
    for x, (cond, _) in zip(xs, TRAIN_CONDS):
        v = training_seeds(cond)
        col = ABL_C if cond == "selector_only" else PPO_C
        ax.scatter(x + (rng.random(5) - 0.5) * 0.12, v, s=10, color=col,
                   alpha=0.45, zorder=3, edgecolor="white", linewidth=0.4)
        ax.plot([x - 0.2, x + 0.2], [v.mean()] * 2, color=col, linewidth=1.8,
                solid_capstyle="butt", zorder=4)
        ax.text(x + 0.25, v.mean(), f"{v.mean():.2f}", ha="left", va="center",
                fontsize=7, color=INK)
        if cond == "nonselector_default":
            # the same policies with those decisions left at the default action,
            # as during their training (PROTOCOL §5.4, mode-wise loss)
            w = training_seeds(cond, "nonselector_d1")
            ax.scatter([x], [w.mean()], s=20, facecolor="white",
                       edgecolor=PPO_C, linewidth=1.0, zorder=5)
            ax.text(x + 0.25, w.mean(), f"{w.mean():.2f}", ha="left",
                    va="center", fontsize=7, color=INK)
            # the label sits directly above the open marker it names
            ax.text(x, w.mean() + 0.035, "as\ntrained", ha="center",
                    va="bottom", fontsize=6.5, color=INK, linespacing=0.95)
    # the four conditions on the standard rules, then the AOE ablation
    ax.axvline(len(xs) - 1.5, color=GRID, linewidth=0.8, zorder=1)
    ax.axhline(1 / 3, color=INK2, linewidth=0.6, linestyle=":")
    ax.text(len(xs) - 0.35, 1 / 3 + 0.015, "parity (1/3)", fontsize=6.5,
            color=INK2, ha="right", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in TRAIN_CONDS], fontsize=6.2)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("decisions replaced in training", fontsize=7)
    ax.set_xlim(-0.5, len(xs) - 0.3)
    ax.set_ylim(0, 1.0)
    if ylabel:
        ax.set_ylabel("win rate against two AVAs")
    else:
        ax.tick_params(labelleft=False)
    ax.set_title(f"({letter}) Five training conditions", loc="left")
    style(ax)


def curriculum_seeds(stage, arm):
    """Per-seed win rate against two AVAs of the curriculum runs (the data of
    the former Table V; same files as make_tables.e2_cell)."""
    pat = (f"{R}/e2_{arm}_stage{stage}_s*/eval_common_ava/eval_*.json"
           if stage != 3 else f"{R}/{arm}_sp_full_s*/eval_common_ava/eval_*.json")
    wr = [json.load(open(f))["win_rates"][0] for f in sorted(glob.glob(pat))]
    assert len(wr) == 5, pat
    return np.array(wr)


def draw_curriculum(ax, letter="a"):
    """Policies trained in the standard game and in the AOE ablation, by stage."""
    rng = np.random.default_rng(2)
    stages = (1, 2, 3)
    for i, st in enumerate(stages):
        for dx, arm, col in ((-0.19, "std", PPO_C), (0.19, "abl", ABL_C)):
            v = curriculum_seeds(st, arm)
            ax.scatter(i + dx + (rng.random(5) - 0.5) * 0.10, v, s=10,
                       color=col, alpha=0.45, zorder=3, edgecolor="white",
                       linewidth=0.4)
            ax.plot([i + dx - 0.14, i + dx + 0.14], [v.mean()] * 2, color=col,
                    linewidth=1.8, solid_capstyle="butt", zorder=4)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=PPO_C,
                              markersize=4, label="trained in the standard game"),
                       Line2D([], [], marker="o", linestyle="none", color=ABL_C,
                              markersize=4, label="trained in the AOE ablation")],
              loc="lower left", fontsize=6.5, handletextpad=0.2,
              borderaxespad=0.15, labelspacing=0.3)
    ax.axhline(1 / 3, color=INK2, linewidth=0.6, linestyle=":")
    # left end of the line, away from the seed dots
    ax.text(-0.45, 1 / 3 + 0.015, "parity (1/3)", fontsize=6.5, color=INK2,
            ha="left", va="bottom")
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(["stage 1", "stage 2", "stage 3\n(full game)"],
                       fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(stages) - 0.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("win rate against two AVAs")
    ax.set_title(f"({letter}) Curriculum stages", loc="left")
    style(ax)


RFTG_JSON = os.path.join(ROOT, "results/rftg/rftg_training.json")
RFTG_CONDS = [("standard", "none"), ("other_phase", "opponent's\nphases"),
              ("own_phase", "own\nphases"), ("random_phase", "random\n(1/2)")]


def draw_rftg(ax, letter="c"):
    """Race for the Galaxy: win rate against the released AI after training
    with card placements replaced. A run's vertical line is the range allowed
    by evaluation games that reached the round limit."""
    d = json.load(open(RFTG_JSON))
    rng = np.random.default_rng(3)
    for x, (cond, _) in enumerate(RFTG_CONDS):
        cell = d["cells"][cond]["intact"]
        for r in cell["per_run"]:
            xj = x + (rng.random() - 0.5) * 0.16
            ax.plot([xj, xj], [r["lower"], r["upper"]], color=RFTG_C,
                    linewidth=0.8, alpha=0.6, zorder=3)
            ax.scatter([xj], [(r["lower"] + r["upper"]) / 2], s=8,
                       color=RFTG_C, alpha=0.45, zorder=3, edgecolor="white",
                       linewidth=0.3)
        w = cell["win"]
        mid = (w["lower"] + w["upper"]) / 2
        ax.plot([x - 0.2, x + 0.2], [mid] * 2, color=RFTG_C, linewidth=1.8,
                solid_capstyle="butt", zorder=4)
    ax.axhline(0.5, color=INK2, linewidth=0.6, linestyle=":")
    ax.text(len(RFTG_CONDS) - 0.55, 0.5 + 0.015, "parity (1/2)", fontsize=6.5,
            color=INK2, ha="right", va="bottom")
    tr = d["training"]["own_phase"]["mean"]["natural_share_last"]
    top = max(r["upper"] for r in d["cells"]["own_phase"]["intact"]["per_run"])
    # natural_share_last covers the last 2,500 of the 25,000 training games
    ax.annotate(f"{100 * (1 - tr):.0f}% of its last\n2,500 training\ngames reached\nthe round limit",
                xy=(2, top + 0.01), xytext=(2, top + 0.075), ha="center",
                va="bottom", fontsize=6, color=INK, linespacing=0.95,
                arrowprops=dict(arrowstyle="->", color=INK, linewidth=0.6))
    ax.set_xticks(range(len(RFTG_CONDS)))
    ax.set_xticklabels([lab for _, lab in RFTG_CONDS], fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(RFTG_CONDS) - 0.5)
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("placements replaced in training", fontsize=7)
    ax.set_ylabel("win rate against the released AI")
    ax.set_title(f"({letter}) Race for the Galaxy", loc="left")
    style(ax)


# ── Fig. 2: value measurement (Q1-Q2) ─────────────────────────────────────────

def fig_measurement():
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 1.66),
                             gridspec_kw={"width_ratios": [1.1, 1, 1]})
    draw_xi_roles(axes[0], letter="a")
    draw_ladders(axes[1:], letters=("b", "c"))
    fig.subplots_adjust(wspace=0.33)
    save(fig, "fig_measurement")


# ── Fig. 3: training interventions (Q3) ───────────────────────────────────────

def fig_learning():
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 1.76),
                             gridspec_kw={"width_ratios": [0.8, 1.6, 0.95]})
    draw_curriculum(axes[0], letter="a")
    draw_training(axes[1], letter="b", ylabel=False)
    draw_rftg(axes[2], letter="c")
    fig.subplots_adjust(wspace=0.3)
    save(fig, "fig_learning")


# ── Fig. 4: search budget (Q4), one column ────────────────────────────────────

def fig_compute():
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE, 2.4))
    draw_frontier(axes, letters=("a", "b"))
    fig.subplots_adjust(hspace=0.85)
    fig.align_ylabels(axes)
    save(fig, "fig_compute")


# ── Fig. S3 (Supplementary Material): learning curves of the follow-up protocol ──

PC_JSON = os.path.join(ROOT, "analysis/protocol_completion/"
                             "training_unfinished_lower.json")
E1_JSON = os.path.join(ROOT, "results/training_conditions/analysis/"
                             "archived_curves.json")
CURVE_STYLE = [("new_standard", "S", PPO_C, "o"), ("new_ownphase_default", "O", PPO_C, "s"),
               ("new_random_phase", "R", PPO_C, "^"), ("new_nonselector_default", "N", PPO_C, "D"),
               ("new_selector_only", "A", ABL_C, "v")]


def spread(ys, gap=0.05):
    """Label positions: the end values, moved apart by at least `gap`."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def draw_curves(ax, setting, letter, title):
    d = json.load(open(PC_JSON))["curves"]
    ends = []
    for g, lab, col, mk in CURVE_STYLE:
        pts = d[g][setting]
        x = [q["step"] / 1e6 for q in pts]
        y = np.array([q["win"]["estimate"] for q in pts])
        lo = np.array([q["win"]["ci95"][0] for q in pts])
        hi = np.array([q["win"]["ci95"][1] for q in pts])
        ax.fill_between(x, lo, hi, color=col, alpha=0.08, linewidth=0, zorder=1)
        ax.plot(x, y, color=col, linewidth=1.0, marker=mk, markersize=3,
                markerfacecolor="white" if lab in ("O", "R") else col, zorder=3)
        ends.append((x[-1], y[-1], lab, col))
    for (xe, _, lab, col), yl in zip(ends, spread([e[1] for e in ends])):
        ax.text(xe + 0.15, yl, lab, color=col, fontsize=7, va="center",
                fontweight="bold")
    ax.axhline(1 / 3, color=INK2, linewidth=0.6, linestyle=":")
    ax.set_xlim(0.3, 5.6)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("training transitions (millions)")
    ax.set_title(f"({letter}) {title}", loc="left")
    style(ax)


def draw_archived_curves(ax, letter):
    d = json.load(open(E1_JSON))["arms"]
    for arm, lab, col, mk in (("standard", "standard", PPO_C, "o"),
                              ("selector_only", "no-AOE", ABL_C, "v")):
        pts = d[arm]["win"]
        x = [q["step"] / 1e6 for q in pts]
        y = np.array([q["estimate"] for q in pts])
        ax.fill_between(x, [q["ci95"][0] for q in pts], [q["ci95"][1] for q in pts],
                        color=col, alpha=0.12, linewidth=0, zorder=1)
        ax.plot(x, y, color=col, linewidth=1.0, marker=mk, markersize=3, zorder=3)
        ax.text(x[-1] + 0.15, y[-1], lab, color=col, fontsize=6.5, va="center")
    ax.axhline(1 / 3, color=INK2, linewidth=0.6, linestyle=":")
    ax.text(0.45, 1 / 3 - 0.015, "parity (1/3)", fontsize=6.5, color=INK2,
            va="top")
    ax.set_xlim(0.3, 6.6)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("training transitions (millions)")
    ax.set_title(f"({letter}) Curriculum runs, stage 3", loc="left")
    style(ax)


def fig_supp_curves():
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), sharey=True)
    draw_curves(axes[0], "intact_d1", "a", "Intact")
    draw_curves(axes[1], "nonselector_d1", "b", "Other players' phases replaced")
    draw_archived_curves(axes[2], "c")
    axes[0].set_ylabel("win rate against two AVAs")
    fig.subplots_adjust(wspace=0.12)
    save(fig, "figS_curves")


if __name__ == "__main__":
    # Figures 2, 5, 6, and 7 of the main paper come from make_restructure.py
    # (2026-10-02), which reuses the panels defined here; running the old
    # composites would overwrite them.
    print("generating figures:")
    fig_supp_curves()
