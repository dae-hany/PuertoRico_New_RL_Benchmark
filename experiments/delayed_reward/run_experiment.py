import os
import subprocess
import pandas as pd
import sys

def main():
    base_dir = os.path.dirname(__file__)
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    sparse_csv = os.path.join(results_dir, "sparse_results.csv")
    dense_csv = os.path.join(results_dir, "dense_results.csv")
    final_csv = os.path.join(results_dir, "learning_data.csv")
    
    train_script = os.path.join(base_dir, "train_eval_ppo.py")
    plot_script = os.path.join(base_dir, "plot_rl_learning_curves.py")
    
    # Common arguments
    total_timesteps = 100000000
    eval_freq = 1000000
    eval_games = 50
    
    print("=" * 60)
    print("Starting Phase 1: Train PPO with Sparse Reward")
    print("=" * 60)
    subprocess.run([
        sys.executable, train_script,
        "--total-timesteps", str(total_timesteps),
        "--eval-freq", str(eval_freq),
        "--eval-games-per-seat", str(eval_games),
        "--out-csv", sparse_csv
    ], check=True)
    
    print("\n" + "=" * 60)
    print("Starting Phase 2: Train PPO with Dense Reward (PBRS)")
    print("=" * 60)
    subprocess.run([
        sys.executable, train_script,
        "--use-pbrs",
        "--total-timesteps", str(total_timesteps),
        "--eval-freq", str(eval_freq),
        "--eval-games-per-seat", str(eval_games),
        "--out-csv", dense_csv
    ], check=True)
    
    print("\n" + "=" * 60)
    print("Merging Results")
    print("=" * 60)
    
    df_sparse = pd.read_csv(sparse_csv)
    df_dense = pd.read_csv(dense_csv)
    
    # Merge on timestep
    df_merged = pd.merge(
        df_sparse.rename(columns={"win_rate": "ppo_win_rate"}),
        df_dense.rename(columns={"win_rate": "ppo_pbrs_win_rate"}),
        on="timestep",
        how="outer"
    ).sort_values("timestep")
    
    df_merged.to_csv(final_csv, index=False)
    print(f"Final merged data saved to {final_csv}")
    
    print("\n" + "=" * 60)
    print("Plotting Learning Curves")
    print("=" * 60)
    subprocess.run([sys.executable, plot_script, "--csv", final_csv], check=True)
    
    print("Experiment fully completed.")

if __name__ == "__main__":
    main()
