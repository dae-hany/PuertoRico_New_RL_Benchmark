"""
plot_results.py — Puerto Rico Benchmark Result Visualization

Generates publication-quality figures from experiment logs.

Usage:
  python experiments/plot_results.py --exp 1         # Random baseline
  python experiments/plot_results.py --exp 3         # PPO learning curves
  python experiments/plot_results.py --exp 4         # DQN learning curves
  python experiments/plot_results.py --exp 34        # PPO + DQN combined
  python experiments/plot_results.py --exp 5         # Final comparison
  python experiments/plot_results.py --exp all       # All available
"""

import argparse
import json
import os
import sys
from typing import List, Dict, Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

COLORS = {
    "PPO":    "#4C72B0",
    "DQN":    "#DD8452",
    "MCTS":   "#55A868",
    "Random": "#C44E52",
    "AVA":    "#8172B2",
}

ROLE_COLORS = {
    "SETTLER":    "#1f77b4",
    "MAYOR":      "#ff7f0e",
    "BUILDER":    "#2ca02c",
    "CRAFTSMAN":  "#d62728",
    "TRADER":     "#9467bd",
    "CAPTAIN":    "#8c564b",
    "PROSPECTOR_1":"#e377c2",
    "PROSPECTOR_2":"#7f7f7f",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: str) -> Dict:
    with open(path) as f:
        return json.load(f)


def smooth(x: List[float], w: int = 5) -> np.ndarray:
    """Simple moving average smoothing."""
    arr = np.array(x, dtype=np.float32)
    if len(arr) <= w:
        return arr
    kernel = np.ones(w) / w
    return np.convolve(arr, kernel, mode="valid")


def set_style():
    plt.rcParams.update({
        "font.family":    "DejaVu Sans",
        "font.size":      11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize":9,
        "grid.alpha":     0.3,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


# ── Exp-1: Random Baseline ────────────────────────────────────────────────────

def plot_exp1(out_dir: str = "results/exp1_random_baseline"):
    path = os.path.join(out_dir, "summary.json")
    if not os.path.exists(path):
        print(f"[skip] Exp-1 summary not found: {path}")
        return

    data = load_json(path)
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Win rate per seat
    ax = axes[0]
    labels = ["Seat 0", "Seat 1", "Seat 2"]
    bars = ax.bar(labels, data["win_rates"], color=["#4C72B0","#DD8452","#55A868"],
                  width=0.5, edgecolor="white")
    ax.axhline(1/3, color="gray", ls="--", lw=1, label="Chance (1/3)")
    ax.set_ylim(0, 0.6)
    ax.set_title("Win Rate by Seat Position (Random × 3)")
    ax.set_ylabel("Win Rate")
    ax.legend()
    for bar, v in zip(bars, data["win_rates"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    # Role selection distribution
    ax = axes[1]
    roles = list(data["role_dist"].keys())
    probs = [data["role_dist"][r] for r in roles]
    colors = [ROLE_COLORS.get(r, "#aaa") for r in roles]
    ax.bar(roles, probs, color=colors, edgecolor="white")
    ax.axhline(1/len(roles), color="gray", ls="--", lw=1, label="Uniform")
    ax.set_title(f"Role Selection Distribution (H={data['role_entropy']:.3f} nats)")
    ax.set_ylabel("Probability")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()

    fig.suptitle(f"Exp-1: Random Baseline  (n={data['n_episodes']} episodes)")
    fig.tight_layout()
    save_path = os.path.join(out_dir, "fig_exp1_random.pdf")
    fig.savefig(save_path, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    print(f"✓ Saved → {save_path}")
    plt.close(fig)


# ── Exp-3/4: Learning Curves ──────────────────────────────────────────────────

def _plot_learning_curves(logs: List[Dict], label: str, color: str,
                           out_dir: str, suffix: str):
    if not logs:
        print(f"[skip] No log data for {label}")
        return

    steps      = [e["step"]        for e in logs]
    win_rates  = [e["win_rate"]    for e in logs]
    mean_vps   = [e["mean_vp"]     for e in logs]
    role_ents  = [e["role_entropy"]for e in logs]
    loss_key   = "pg_loss" if "pg_loss" in logs[0] else "dqn_loss"
    losses     = [e.get(loss_key, 0) for e in logs]

    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    sw = 5  # smoothing window

    def _plot(ax, ys, title, ylabel, baseline=None):
        ax.plot(steps, ys, alpha=0.3, color=color, lw=1)
        sm = smooth(ys, sw)
        sm_steps = steps[sw-1:] if len(steps) >= sw else steps
        ax.plot(sm_steps[:len(sm)], sm, color=color, lw=2, label=label)
        if baseline is not None:
            ax.axhline(baseline, color="gray", ls="--", lw=1, label="Random baseline")
            ax.legend()
        ax.set_title(title)
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{x/1e6:.1f}M"))
        ax.grid(True)

    _plot(axes[0,0], win_rates, "Win Rate (Self-Play)", "Win Rate", baseline=1/3)
    _plot(axes[0,1], mean_vps,  "Mean Total VP",        "VP")
    _plot(axes[1,0], role_ents, "Role Selection Entropy","Entropy (nats)",
          baseline=np.log(6))
    _plot(axes[1,1], losses,    f"{loss_key.replace('_',' ').title()}", "Loss")

    fig.suptitle(f"{label} Self-Play Training Curves  "
                 f"(total={max(steps)/1e6:.1f}M steps)")
    fig.tight_layout()
    save_path = os.path.join(out_dir, f"fig_learning_curves{suffix}.pdf")
    fig.savefig(save_path, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf",".png"), bbox_inches="tight", dpi=150)
    print(f"✓ Saved → {save_path}")
    plt.close(fig)


def _plot_role_dist_progression(logs: List[Dict], label: str,
                                 out_dir: str, suffix: str):
    """Heatmap: role selection distribution across early/mid/late training."""
    if not logs:
        return
    n = len(logs)
    thirds = [logs[:n//3], logs[n//3:2*n//3], logs[2*n//3:]]
    phase_labels = ["Early", "Mid", "Late"]
    roles = list(logs[0]["role_dist"].keys())

    mat = np.zeros((len(roles), 3), dtype=np.float32)
    for col, phase in enumerate(thirds):
        for row, r in enumerate(roles):
            vals = [e["role_dist"].get(r, 0) for e in phase]
            mat[row, col] = np.mean(vals)

    set_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(phase_labels)
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(roles)
    ax.set_title(f"{label} — Role Selection Distribution Shift")
    ax.set_xlabel("Training Phase")
    ax.set_ylabel("Role")
    plt.colorbar(im, ax=ax, label="Selection Probability")

    for row in range(len(roles)):
        for col in range(3):
            ax.text(col, row, f"{mat[row,col]:.2f}", ha="center", va="center",
                    fontsize=8, color="black" if mat[row,col] < 0.3 else "white")

    fig.tight_layout()
    save_path = os.path.join(out_dir, f"fig_role_dist{suffix}.pdf")
    fig.savefig(save_path, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf",".png"), bbox_inches="tight", dpi=150)
    print(f"✓ Saved → {save_path}")
    plt.close(fig)


def plot_exp3(out_dir: str = "results/exp3_ppo"):
    log_path = os.path.join(out_dir, "training_log.jsonl")
    if not os.path.exists(log_path):
        print(f"[skip] PPO log not found: {log_path}")
        return
    logs = load_jsonl(log_path)
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    _plot_learning_curves(logs, "PPO", COLORS["PPO"], plot_dir, "_ppo")
    _plot_role_dist_progression(logs, "PPO", plot_dir, "_ppo")


def plot_exp4(out_dir: str = "results/exp4_dqn"):
    log_path = os.path.join(out_dir, "training_log.jsonl")
    if not os.path.exists(log_path):
        print(f"[skip] DQN log not found: {log_path}")
        return
    logs = load_jsonl(log_path)
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    _plot_learning_curves(logs, "DQN", COLORS["DQN"], plot_dir, "_dqn")
    _plot_role_dist_progression(logs, "DQN", plot_dir, "_dqn")


def plot_exp34_combined():
    """Overlay PPO and DQN learning curves for direct comparison."""
    ppo_path = "results/exp3_ppo/training_log.jsonl"
    dqn_path = "results/exp4_dqn/training_log.jsonl"
    ppo_logs = load_jsonl(ppo_path) if os.path.exists(ppo_path) else []
    dqn_logs = load_jsonl(dqn_path) if os.path.exists(dqn_path) else []

    if not ppo_logs and not dqn_logs:
        print("[skip] No training logs found for combined plot")
        return

    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for logs, label, color in [(ppo_logs, "PPO", COLORS["PPO"]),
                                (dqn_logs, "DQN", COLORS["DQN"])]:
        if not logs:
            continue
        steps     = [e["step"]         for e in logs]
        win_rates = [e["win_rate"]      for e in logs]
        role_ents = [e["role_entropy"]  for e in logs]
        mean_vps  = [e["mean_vp"]       for e in logs]
        sw = 5

        for ax, ys, title, ylabel, baseline in [
            (axes[0], win_rates, "Win Rate",           "Win Rate",       1/3),
            (axes[1], mean_vps,  "Mean Total VP",      "VP",             None),
            (axes[2], role_ents, "Role Entropy (nats)","Entropy (nats)", np.log(6)),
        ]:
            ax.plot(steps, ys, alpha=0.2, color=color, lw=1)
            sm = smooth(ys, sw)
            sm_steps = steps[sw-1:len(sm)+sw-1]
            ax.plot(sm_steps[:len(sm)], sm, color=color, lw=2, label=label)
            ax.set_title(title)
            ax.set_xlabel("Env Steps")
            ax.set_ylabel(ylabel)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                lambda x, _: f"{x/1e6:.1f}M"))
            ax.grid(True)
            if baseline:
                ax.axhline(baseline, color="gray", ls="--", lw=1)

    for ax in axes:
        ax.legend()

    fig.suptitle("PPO vs DQN Self-Play — Combined Learning Curves")
    fig.tight_layout()
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "fig_ppo_dqn_combined.pdf")
    fig.savefig(save_path, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf",".png"), bbox_inches="tight", dpi=150)
    print(f"✓ Saved → {save_path}")
    plt.close(fig)


# ── Exp-5: Final Comparison ───────────────────────────────────────────────────

def plot_exp5(out_dir: str = "results/exp5_final_eval"):
    summary_path = os.path.join(out_dir, "comparison_summary.json")
    if not os.path.exists(summary_path):
        print(f"[skip] Exp-5 summary not found: {summary_path}")
        return

    data = load_json(summary_path)
    set_style()

    # Win rate bar chart
    labels    = list(data.keys())
    win_rates = [data[k]["win_rates"][0] for k in labels]  # player_0's win rate
    colors    = []
    for lbl in labels:
        if "PPO"    in lbl: colors.append(COLORS["PPO"])
        elif "DQN"  in lbl: colors.append(COLORS["DQN"])
        elif "MCTS" in lbl: colors.append(COLORS["MCTS"])
        else:               colors.append(COLORS["Random"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    bars = ax.bar(range(len(labels)), win_rates, color=colors, edgecolor="white")
    ax.axhline(1/3, color="gray", ls="--", lw=1, label="Chance (1/3)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.split("-")[0] for l in labels], rotation=20)
    ax.set_ylabel("Win Rate (Agent vs AVA×2)")
    ax.set_title("Final Agent Win Rates")
    ax.legend()
    for bar, v in zip(bars, win_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    # Mean VP bar chart
    ax = axes[1]
    mean_vps = [data[k]["mean_vp"][0] for k in labels]
    ax.bar(range(len(labels)), mean_vps, color=colors, edgecolor="white")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.split("-")[0] for l in labels], rotation=20)
    ax.set_ylabel("Mean Total VP")
    ax.set_title("Final Agent Mean VP")

    fig.suptitle("Exp-5: Final Comparison — Agent Performance")
    fig.tight_layout()
    save_path = os.path.join(out_dir, "fig_exp5_comparison.pdf")
    fig.savefig(save_path, bbox_inches="tight")
    fig.savefig(save_path.replace(".pdf",".png"), bbox_inches="tight", dpi=150)
    print(f"✓ Saved → {save_path}")
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Plot Puerto Rico experiment results")
    p.add_argument("--exp", type=str, default="all",
                   choices=["1","3","4","34","5","all"],
                   help="Which experiment(s) to plot")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)
    exp = args.exp

    if exp in ("1", "all"):   plot_exp1()
    if exp in ("3", "all"):   plot_exp3()
    if exp in ("4", "all"):   plot_exp4()
    if exp in ("34", "all"):  plot_exp34_combined()
    if exp in ("5", "all"):   plot_exp5()


if __name__ == "__main__":
    main()
