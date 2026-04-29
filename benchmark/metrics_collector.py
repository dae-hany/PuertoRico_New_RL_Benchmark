import json
import os
import numpy as np

class BenchmarkMetricsCollector:
    """
    Collects and aggregates metrics for the Puerto Rico RL Benchmark Platform.
    Focuses on validating the 4 core challenges:
    1. Action Drafting (Role Selection Profiles)
    2. Resource Scarcity (Contention)
    3. Economic Planning Horizon (VP Margins & Game Length)
    4. Stochastic Uncertainty (Performance under Random vs Fixed seeds)
    """
    def __init__(self, run_name: str, output_dir: str = "report/benchmark"):
        self.run_name = run_name
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Trackers
        self.role_selections = {}
        self.resource_contention = 0
        self.total_episodes = 0
        self.episode_lengths = []
        self.vp_margins = []
        
        self.agent_scores = {}

    def add_episode_data(self, info: dict, length: int):
        self.total_episodes += 1
        self.episode_lengths.append(length)
        
        if "episode_metrics" in info:
            metrics = info["episode_metrics"]
            
            # Aggregate role selections
            for role, count in metrics.get("role_selections", {}).items():
                self.role_selections[role] = self.role_selections.get(role, 0) + count
                
            self.resource_contention += metrics.get("resource_contention_events", 0)
            
        if "final_scores" in info:
            scores = [score[0] for score in info["final_scores"]]
            if len(scores) > 1:
                sorted_scores = sorted(scores, reverse=True)
                margin = sorted_scores[0] - sorted_scores[1]
                self.vp_margins.append(margin)
                
            for idx, score_tuple in enumerate(info["final_scores"]):
                agent_name = f"player_{idx}"
                if agent_name not in self.agent_scores:
                    self.agent_scores[agent_name] = []
                self.agent_scores[agent_name].append(score_tuple[0])

    def save_report(self):
        report = {
            "run_name": self.run_name,
            "total_episodes": self.total_episodes,
            "avg_episode_length": float(np.mean(self.episode_lengths)) if self.episode_lengths else 0.0,
            "avg_vp_margin": float(np.mean(self.vp_margins)) if self.vp_margins else 0.0,
            "action_drafting": {
                "total_role_selections": self.role_selections
            },
            "resource_scarcity": {
                "total_contention_events": self.resource_contention,
                "avg_contention_per_episode": self.resource_contention / max(1, self.total_episodes)
            },
            "agent_performance": {
                agent: {
                    "avg_score": float(np.mean(scores)),
                    "std_score": float(np.std(scores))
                } for agent, scores in self.agent_scores.items()
            }
        }
        
        report_path = os.path.join(self.output_dir, f"{self.run_name}_benchmark_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=4)
        
        print(f"Benchmark report saved to {report_path}")
