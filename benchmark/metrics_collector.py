import json
import os
import numpy as np
import math

class BenchmarkMetricsCollector:
    """
    Collects and aggregates granular metrics for the Puerto Rico RL Benchmark Platform.
    Focuses on validating the 4 core challenges:
    1. Action Drafting (Role Selection Profiles & Mode Collapse Entropy)
    2. Resource Scarcity (Detailed Contention: Wasted, Blocked)
    3. Economic Planning Horizon (VP Breakdown & Engine Quality)
    4. Multi-Agent Dynamics (Seat Advantage)
    """
    def __init__(self, run_name: str, output_dir: str = "report/benchmark"):
        self.run_name = run_name
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Trackers
        self.role_selections = {}
        self.detailed_contention = {
            "blocked_production": 0,
            "blocked_trading": 0,
            "wasted_goods": 0
        }
        self.total_episodes = 0
        self.episode_lengths = []
        self.vp_margins = []
        
        # Agent specific granular trackers
        self.agent_stats = {}

    def add_episode_data(self, info: dict, length: int):
        self.total_episodes += 1
        self.episode_lengths.append(length)
        
        if "episode_metrics" in info:
            metrics = info["episode_metrics"]
            
            # Aggregate role selections
            for role, count in metrics.get("role_selections", {}).items():
                self.role_selections[role] = self.role_selections.get(role, 0) + count
                
            # Aggregate detailed contention
            dc = metrics.get("detailed_contention", {})
            self.detailed_contention["blocked_production"] += dc.get("blocked_production", 0)
            self.detailed_contention["blocked_trading"] += dc.get("blocked_trading", 0)
            self.detailed_contention["wasted_goods"] += dc.get("wasted_goods", 0)
            
            # Aggregate player stats
            player_stats = metrics.get("player_stats", {})
            for agent, stats in player_stats.items():
                if agent not in self.agent_stats:
                    self.agent_stats[agent] = {
                        "total_vp": [], "shipping_vp": [], "building_vp": [], "bonus_vp": [],
                        "goods_produced": [], "doubloons_earned": []
                    }
                for k in ["total_vp", "shipping_vp", "building_vp", "bonus_vp", "goods_produced", "doubloons_earned"]:
                    if k in stats:
                        self.agent_stats[agent][k].append(stats[k])

            # VP margin computation using total_vp
            scores = [stats.get("total_vp", 0) for stats in player_stats.values()]
            if len(scores) > 1:
                sorted_scores = sorted(scores, reverse=True)
                margin = sorted_scores[0] - sorted_scores[1]
                self.vp_margins.append(margin)
        
        # Legacy support for older baselines that use final_scores
        elif "final_scores" in info:
            scores = [score[0] for score in info["final_scores"]]
            if len(scores) > 1:
                sorted_scores = sorted(scores, reverse=True)
                margin = sorted_scores[0] - sorted_scores[1]
                self.vp_margins.append(margin)
                
            for idx, score_tuple in enumerate(info["final_scores"]):
                agent_name = f"player_{idx}"
                if agent_name not in self.agent_stats:
                    self.agent_stats[agent_name] = {"total_vp": []}
                self.agent_stats[agent_name]["total_vp"].append(score_tuple[0])

    def save_report(self):
        # Calculate Role Selection Entropy (Mode Collapse Metric)
        total_selections = sum(self.role_selections.values())
        role_entropy = 0.0
        if total_selections > 0:
            for count in self.role_selections.values():
                if count > 0:
                    p = count / total_selections
                    role_entropy -= p * math.log(p)

        # Calculate Win Rates (Seat Advantage Metric)
        wins = {agent: 0 for agent in self.agent_stats.keys()}
        for i in range(self.total_episodes):
            max_score = -1
            winners = []
            for agent, stats in self.agent_stats.items():
                if i < len(stats.get("total_vp", [])):
                    score = stats["total_vp"][i]
                    if score > max_score:
                        max_score = score
                        winners = [agent]
                    elif score == max_score:
                        winners.append(agent)
            for w in winners:
                wins[w] += 1 / len(winners)

        report = {
            "run_name": self.run_name,
            "total_episodes": self.total_episodes,
            "avg_episode_length": float(np.mean(self.episode_lengths)) if self.episode_lengths else 0.0,
            "avg_vp_margin": float(np.mean(self.vp_margins)) if self.vp_margins else 0.0,
            "action_drafting": {
                "total_role_selections": self.role_selections,
                "role_selection_entropy": role_entropy,
                "max_possible_entropy": math.log(8) # 8 active roles
            },
            "resource_scarcity": {
                "total_contention_events": sum(self.detailed_contention.values()),
                "avg_contention_per_episode": sum(self.detailed_contention.values()) / max(1, self.total_episodes),
                "detailed_contention": self.detailed_contention
            },
            "economic_engine": {},
            "agent_performance": {}
        }
        
        for agent, stats in self.agent_stats.items():
            report["agent_performance"][agent] = {
                "win_rate": wins[agent] / max(1, self.total_episodes),
                "avg_total_vp": float(np.mean(stats.get("total_vp", [0]))),
                "std_total_vp": float(np.std(stats.get("total_vp", [0]))),
                "vp_breakdown": {
                    "shipping_vp": float(np.mean(stats.get("shipping_vp", [0]))),
                    "building_vp": float(np.mean(stats.get("building_vp", [0]))),
                    "bonus_vp": float(np.mean(stats.get("bonus_vp", [0])))
                },
                "engine_metrics": {
                    "goods_produced": float(np.mean(stats.get("goods_produced", [0]))),
                    "doubloons_earned": float(np.mean(stats.get("doubloons_earned", [0])))
                }
            }

        report_path = os.path.join(self.output_dir, f"{self.run_name}_benchmark_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=4)
        
        print(f"Benchmark report saved to {report_path}")
