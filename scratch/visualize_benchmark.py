import os
import glob
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Setup style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_context("talk")
sns.set_palette("muted")

REPORTS_DIR = "report/benchmark"
FIGURES_DIR = "report/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# Find latest JSON for each agent
def get_latest_report(agent_prefix):
    files = glob.glob(os.path.join(REPORTS_DIR, f"{agent_prefix}_*.json"))
    if not files:
        return None
    # Sort by timestamp
    files.sort(key=os.path.getmtime, reverse=True)
    with open(files[0], 'r') as f:
        return json.load(f)

mcts_data = get_latest_report("mcts_baseline")
ppo_data = get_latest_report("ppo_mp_baseline")
dqn_data = get_latest_report("dqn_mp_baseline")

data = {
    "MCTS (Planning)": mcts_data,
    "PPO (On-Policy)": ppo_data,
    "Double DQN (Off-Policy)": dqn_data
}

# Ensure data exists
for k, v in data.items():
    if v is None:
        print(f"Missing data for {k}")
        exit(1)

# 1. Action Drafting (Role Selection Distribution)
roles = ["SETTLER", "MAYOR", "BUILDER", "CRAFTSMAN", "TRADER", "CAPTAIN"]
role_data = []

for agent, d in data.items():
    total_selections = sum(d["action_drafting"]["total_role_selections"][r] for r in roles)
    for r in roles:
        count = d["action_drafting"]["total_role_selections"][r]
        pct = (count / total_selections) * 100
        role_data.append({"Agent": agent, "Role": r, "Percentage": pct})

df_roles = pd.DataFrame(role_data)

plt.figure(figsize=(12, 7))
sns.barplot(data=df_roles, x="Agent", y="Percentage", hue="Role")
plt.title("Action Drafting: Role Selection Distribution (Mode Collapse in DQN)", fontsize=16, pad=20)
plt.ylabel("Selection Frequency (%)")
plt.xlabel("")
plt.ylim(0, 35)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "role_distribution.png"), dpi=300)
plt.close()

# 2. Resource Scarcity (Contention Events)
contention_data = []
for agent, d in data.items():
    contention_data.append({"Agent": agent, "Avg Contention": d["resource_scarcity"]["avg_contention_per_episode"]})

df_cont = pd.DataFrame(contention_data)

plt.figure(figsize=(8, 6))
sns.barplot(data=df_cont, x="Agent", y="Avg Contention", hue="Agent", palette=["#2ecc71", "#3498db", "#e74c3c"], legend=False)
plt.title("Resource Scarcity: Indirect Interference (Contention)", fontsize=16, pad=20)
plt.ylabel("Avg Contention Events / Episode")
plt.xlabel("")
for i, v in enumerate(df_cont["Avg Contention"]):
    plt.text(i, v + 0.5, f"{v:.1f}", ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "contention_events.png"), dpi=300)
plt.close()

# 3. Planning Horizon (Episode Length & Score)
perf_data = []
for agent, d in data.items():
    ep_len = d["avg_episode_length"]
    # get max score among players
    max_score = max(d["agent_performance"][p]["avg_total_vp"] for p in ["player_0", "player_1", "player_2"])
    perf_data.append({"Agent": agent, "Avg Episode Length": ep_len, "Max Player Score": max_score})

df_perf = pd.DataFrame(perf_data)

fig, ax1 = plt.subplots(figsize=(10, 6))
color = '#e67e22'
ax1.set_ylabel('Avg Episode Length (Steps)', color=color, fontweight='bold')
sns.barplot(data=df_perf, x="Agent", y="Avg Episode Length", ax=ax1, color=color, alpha=0.8)
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()  
color = '#9b59b6'
ax2.set_ylabel('Highest Avg Score (VP)', color=color, fontweight='bold')  
sns.lineplot(data=df_perf, x="Agent", y="Max Player Score", ax=ax2, color=color, marker='o', markersize=12, linewidth=3)
ax2.tick_params(axis='y', labelcolor=color)
ax2.set_ylim(20, 50)

for i, v in enumerate(df_perf["Max Player Score"]):
    ax2.text(i, v + 1, f"{v:.1f}", ha='center', va='bottom', color=color, fontweight='bold')

plt.title("Economic Planning Horizon: Efficiency vs Score", fontsize=16, pad=20)
fig.tight_layout()  
plt.savefig(os.path.join(FIGURES_DIR, "planning_efficiency.png"), dpi=300)
plt.close()

print(f"Visualizations saved to {FIGURES_DIR}")
