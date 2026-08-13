"""
analyze_seeds.py — RQ3-C3: Multi-seed variance analysis for PPO self-play training.

LEGACY (pre-revision): the hardcoded run dirs (ppo_v2 = seed 0, ppo_seed1..4)
predate results/rerun_20260804/ and the corrected trainer. Kept only to
reproduce the original-submission analysis; point SEED_DIRS at
results/rerun_20260804/std_sp_full_s* for corrected-run curves.

Loads eval_log.csv from 5 seeds, computes mean ± std win_rate per training
step, and prints a summary table.

Usage:
  python analyze_seeds.py [--out results/rq3_c3_analysis.csv]
"""

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

SEED_DIRS = [
    "results/ppo_v2",       # seed 0
    "results/ppo_seed1",
    "results/ppo_seed2",
    "results/ppo_seed3",
    "results/ppo_seed4",
]


def load_eval_log(path: str) -> dict[int, float]:
    """Returns {step: win_rate} from an eval_log.csv."""
    result = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            result[int(row["step"])] = float(row["win_rate"])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="results/rq3_c3_analysis.csv")
    args = p.parse_args()

    os.chdir(ROOT)

    # Load all seeds
    all_data: list[dict[int, float]] = []
    for d in SEED_DIRS:
        path = os.path.join(d, "eval_log.csv")
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found — skipping")
            continue
        data = load_eval_log(path)
        all_data.append(data)
        print(f"  Loaded {path}: {len(data)} checkpoints")

    if not all_data:
        print("No eval logs found.")
        return

    # Common steps across all loaded seeds
    common_steps = sorted(set.intersection(*[set(d.keys()) for d in all_data]))
    print(f"\n{len(all_data)} seeds loaded, {len(common_steps)} common checkpoints\n")

    rows = []
    for step in common_steps:
        values = [d[step] for d in all_data]
        rows.append({
            "step":           step,
            "mean_win_rate":  float(np.mean(values)),
            "std_win_rate":   float(np.std(values)),
            "min_win_rate":   float(np.min(values)),
            "max_win_rate":   float(np.max(values)),
            "n_seeds":        len(values),
        })

    # Print summary table
    print(f"{'Step':>12}  {'Mean':>6}  {'Std':>6}  {'Min':>6}  {'Max':>6}")
    print("-" * 50)
    for r in rows:
        print(f"{r['step']:>12,}  {r['mean_win_rate']:>6.3f}  {r['std_win_rate']:>6.3f}"
              f"  {r['min_win_rate']:>6.3f}  {r['max_win_rate']:>6.3f}")

    # Overall stats
    all_stds = [r["std_win_rate"] for r in rows]
    all_means = [r["mean_win_rate"] for r in rows]
    print(f"\nOverall mean win_rate across all steps and seeds : {np.mean(all_means):.3f}")
    print(f"Mean std across steps                            : {np.mean(all_stds):.3f}")
    print(f"Max std at any step                              : {max(all_stds):.3f}  "
          f"(step {rows[all_stds.index(max(all_stds))]['step']:,})")

    # Save CSV
    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        fieldnames = ["step", "mean_win_rate", "std_win_rate", "min_win_rate",
                      "max_win_rate", "n_seeds"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
