import os
import torch
import numpy as np
import torch.multiprocessing as mp
from configs.constants import BUILDING_DATA, BuildingType
from utils.env_wrappers import flatten_dict_observation


def _worker_run_games(args):
    permutation, agent_instances, num_games, obs_dim, action_dim = args
    from env.pr_env import PuertoRicoEnv
    from agents.action_value_agent import ActionValueAgent
    
    env = PuertoRicoEnv(num_players=len(permutation), max_game_steps=1500)
    
    # Connect ActionValueAgent and heuristics to the new env
    for name, agent in agent_instances.items():
        if hasattr(agent, "set_env"):
            agent.set_env(env)
    
    evaluator = GameEvaluator(env, obs_dim, action_dim)
    return evaluator.run_permutation(permutation, agent_instances, num_games)


class GameEvaluator:
    def __init__(self, env, obs_dim: int, action_dim: int):
        self.env = env
        self.obs_dim = obs_dim
        self.action_dim = action_dim

    # ------------------------------------------------------------------
    # Phase-value helper (for APA / PPA computation)
    # ------------------------------------------------------------------
    def _compute_phase_values(self) -> list[float]:
        """
        Approximate current game value per player using full heuristic.
        Captures confirmed VP, goods, doubloons, and infrastructure potential.
        """
        if not hasattr(self, '_val_agent'):
            from agents.action_value_agent import ActionValueAgent
            self._val_agent = ActionValueAgent(self.action_dim)
            self._val_agent.set_env(self.env)
            
        values = []
        for p_idx in range(len(self.env.game.players)):
            val = self._val_agent._compute_heuristic(self.env.game, p_idx)
            values.append(float(val))
        return values

    def _compute_ppo_phase_values(self, ppo_model) -> list[float]:
        """
        Compute current game value per player using the provided PPO model's Value Network.
        """
        import copy
        values = []
        base_env = getattr(self.env, "unwrapped", self.env)
        full_obs = base_env._get_obs()
        obs_space = base_env.observation_space("player_0")["observation"]
        
        for p_idx in range(len(base_env.game.players)):
            obs_copy = copy.deepcopy(full_obs)
            obs_copy["global_state"]["current_player"] = np.array([p_idx], dtype=np.float32)
            
            flat_obs = flatten_dict_observation(obs_copy, obs_space)
            obs_t = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
            
            with torch.no_grad():
                val = ppo_model.get_value(obs_t)
                values.append(float(val.item()))
        return values

    # ------------------------------------------------------------------
    # Parallel execution (spawns N workers)
    # ------------------------------------------------------------------
    def run_permutation_parallel(self, permutation, agent_instances, num_games: int,
                                  num_workers: int | None = None) -> dict:
        if num_workers is None:
            num_workers = max(1, (os.cpu_count() or 4) - 2)
        num_workers = min(num_workers, num_games)

        base = num_games // num_workers
        remainder = num_games % num_workers
        worker_args = [
            (permutation, agent_instances, base + (1 if i < remainder else 0),
             self.obs_dim, self.action_dim)
            for i in range(num_workers)
        ]

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=num_workers) as pool:
            results = pool.map(_worker_run_games, worker_args)

        aggregated = {
            "win_counts":  {n: 0 for n in permutation},
            "score_sums":  {n: 0 for n in permutation},
            "raw_results": [],
            "total_games": 0,
        }
        for res in results:
            for n in permutation:
                aggregated["win_counts"][n] += res["win_counts"][n]
                aggregated["score_sums"][n] += res["score_sums"][n]
            aggregated["raw_results"].extend(res["raw_results"])
            aggregated["total_games"] += res["total_games"]
        return aggregated

    # ------------------------------------------------------------------
    # Single-process permutation runner
    # ------------------------------------------------------------------
    def run_permutation(self, permutation: tuple, agent_instances: dict,
                        num_games: int) -> dict:
        """
        permutation : ordered tuple of agent names filling player seats.
        agent_instances : name → model/bot object.
        Returns aggregated stats + raw per-game records.
        """
        win_counts  = {n: 0 for n in permutation}
        score_sums  = {n: 0 for n in permutation}
        raw_results: list[dict] = []

        ppo_model = None
        for agent_obj in agent_instances.values():
            if type(agent_obj).__name__ == "PPOAgent":
                ppo_model = agent_obj
                break

        for _ in range(num_games):
            self.env.reset()

            # Reset per-game strategy for rule-based bots
            for agent_obj in agent_instances.values():
                if callable(getattr(agent_obj, "reset_strategy", None)):
                    agent_obj.reset_strategy()

            game_length   = 0
            role_counts   = {n: [0] * 8 for n in permutation}
            apa_heu_accum = {n: 0.0 for n in permutation}
            ppa_heu_accum = {n: 0.0 for n in permutation}
            apa_val_accum = {n: 0.0 for n in permutation}
            ppa_val_accum = {n: 0.0 for n in permutation}
            role_owner_idx: int | None = None
            phase_start_vals_heu: list[float] | None = None
            phase_start_vals_val: list[float] | None = None
            value_pairs: list[tuple] = []

            # PettingZoo AEC loop
            for agent_id in self.env.agent_iter():
                obs, reward, termination, truncation, info = self.env.last()

                if termination or truncation:
                    self.env.step(None)
                    continue

                player_idx    = int(agent_id.split("_")[1])
                curr_name     = permutation[player_idx]
                agent_model   = agent_instances[curr_name]
                action        = self._get_agent_action(agent_model, obs)

                # --- Role selection bookkeeping ---
                if 0 <= action <= 7 and obs["action_mask"][action] == 1:
                    role_counts[curr_name][action] += 1

                    # APA/PPA: close previous phase, open new one
                    if role_owner_idx is not None:
                        end_vals_heu = self._compute_phase_values()
                        end_vals_val = self._compute_ppo_phase_values(ppo_model) if ppo_model else None

                        if phase_start_vals_heu is not None:
                            deltas_heu = [end_vals_heu[j] - phase_start_vals_heu[j] for j in range(len(permutation))]
                            owner_d_heu  = deltas_heu[role_owner_idx]
                            others_d_heu = [deltas_heu[j] for j in range(len(permutation)) if j != role_owner_idx]
                            avg_oth_heu  = sum(others_d_heu) / max(1, len(others_d_heu))
                            apa_heu_accum[permutation[role_owner_idx]] += owner_d_heu - avg_oth_heu
                            for j in range(len(permutation)):
                                if j != role_owner_idx:
                                    ppa_heu_accum[permutation[j]] += deltas_heu[j] - owner_d_heu

                        if ppo_model and phase_start_vals_val is not None and end_vals_val is not None:
                            deltas_val = [end_vals_val[j] - phase_start_vals_val[j] for j in range(len(permutation))]
                            owner_d_val  = deltas_val[role_owner_idx]
                            others_d_val = [deltas_val[j] for j in range(len(permutation)) if j != role_owner_idx]
                            avg_oth_val  = sum(others_d_val) / max(1, len(others_d_val))
                            apa_val_accum[permutation[role_owner_idx]] += owner_d_val - avg_oth_val
                            for j in range(len(permutation)):
                                if j != role_owner_idx:
                                    ppa_val_accum[permutation[j]] += deltas_val[j] - owner_d_val

                    role_owner_idx   = player_idx
                    phase_start_vals_heu = self._compute_phase_values()
                    phase_start_vals_val = self._compute_ppo_phase_values(ppo_model) if ppo_model else None
                    
                    if ppo_model and phase_start_vals_val is not None:
                        for idx_p in range(len(permutation)):
                            value_pairs.append((phase_start_vals_heu[idx_p], phase_start_vals_val[idx_p], game_length))

                self.env.step(action)
                game_length += 1

            # Close final phase
            if role_owner_idx is not None:
                end_vals_heu = self._compute_phase_values()
                end_vals_val = self._compute_ppo_phase_values(ppo_model) if ppo_model else None

                if phase_start_vals_heu is not None:
                    deltas_heu = [end_vals_heu[j] - phase_start_vals_heu[j] for j in range(len(permutation))]
                    owner_d_heu  = deltas_heu[role_owner_idx]
                    others_d_heu = [deltas_heu[j] for j in range(len(permutation)) if j != role_owner_idx]
                    avg_oth_heu  = sum(others_d_heu) / max(1, len(others_d_heu))
                    apa_heu_accum[permutation[role_owner_idx]] += owner_d_heu - avg_oth_heu
                    for j in range(len(permutation)):
                        if j != role_owner_idx:
                            ppa_heu_accum[permutation[j]] += deltas_heu[j] - owner_d_heu

                if ppo_model and phase_start_vals_val is not None and end_vals_val is not None:
                    deltas_val = [end_vals_val[j] - phase_start_vals_val[j] for j in range(len(permutation))]
                    owner_d_val  = deltas_val[role_owner_idx]
                    others_d_val = [deltas_val[j] for j in range(len(permutation)) if j != role_owner_idx]
                    avg_oth_val  = sum(others_d_val) / max(1, len(others_d_val))
                    apa_val_accum[permutation[role_owner_idx]] += owner_d_val - avg_oth_val
                    for j in range(len(permutation)):
                        if j != role_owner_idx:
                            ppa_val_accum[permutation[j]] += deltas_val[j] - owner_d_val

            # --- Final scores & VP decomposition ---
            scores_raw = self.env.game.get_scores()   # [(total_vp, tiebreaker), ...]
            scores:     dict[str, float] = {}
            ranks:      dict[str, int]   = {}
            vp_decomp:  dict[str, dict]  = {}

            for p_idx in range(len(permutation)):
                name      = permutation[p_idx]
                total_vp  = scores_raw[p_idx][0]
                ship_vp   = self.env.game.players[p_idx].vp_chips
                scores[name]    = total_vp
                vp_decomp[name] = {
                    "shipping": ship_vp,
                    "building": max(0, total_vp - ship_vp),
                }

            max_score = max(scores.values())
            sorted_names = sorted(scores, key=lambda k: scores[k], reverse=True)
            for rank, name in enumerate(sorted_names, start=1):
                ranks[name] = rank

            for name in scores:
                if scores[name] == max_score:
                    win_counts[name] += 1
                    ranks[name] = 1
                score_sums[name] += scores[name]

            raw_results.append({
                "scores":      scores,
                "ranks":       ranks,
                "game_length": game_length,
                "role_counts": role_counts,
                "apa_heu":     apa_heu_accum,
                "ppa_heu":     ppa_heu_accum,
                "apa_val":     apa_val_accum,
                "ppa_val":     ppa_val_accum,
                "vp_decomp":   vp_decomp,
                "value_pairs": value_pairs,
            })

        return {
            "win_counts":  win_counts,
            "score_sums":  score_sums,
            "raw_results": raw_results,
            "total_games": num_games,
        }

    # ------------------------------------------------------------------
    # Type-safe action dispatch
    # ------------------------------------------------------------------
    def _get_agent_action(self, agent_model, obs: dict) -> int:
        """
        Unified action getter.
        Dispatch is type-based, NOT name-based, to avoid fragile string matching.
        """
        from agents.shipping_rush_agent import ShippingRushAgent
        from agents.factory_rule_based_agent import FactoryRuleBasedAgent
        from agents.action_value_agent import ActionValueAgent
        from agents.trade_building_agent import TradeBuildingAgent

        flat_obs = flatten_dict_observation(
            obs["observation"],
            self.env.observation_space("player_0")["observation"]
        )
        mask     = obs["action_mask"]

        obs_t  = torch.as_tensor(flat_obs, dtype=torch.float32).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            if isinstance(agent_model, (ShippingRushAgent, FactoryRuleBasedAgent)):
                player_idx = int(obs["observation"]["global_state"]["current_player"][0])
                act, _, _, _ = agent_model.get_action_and_value(
                    obs_t, mask_t,
                    obs_dict=obs["observation"], player_idx=player_idx
                )

            elif isinstance(agent_model, TradeBuildingAgent):
                # TradeBuildingAgent inherits ActionValueAgent — same env-based dispatch
                if agent_model._env is None:
                    agent_model.set_env(self.env)
                act, _, _, _ = agent_model.get_action_and_value(obs_t, mask_t)

            elif isinstance(agent_model, ActionValueAgent):
                # Ensure env is connected for ActionValueAgent
                if agent_model._env is None:
                    agent_model.set_env(self.env)
                act, _, _, _ = agent_model.get_action_and_value(obs_t, mask_t)

            else:
                # Standard PPOAgent or BaseHeuristicBot (RandomBot, etc.)
                act, _, _, _ = agent_model.get_action_and_value(obs_t, mask_t)

        return int(act.item())
