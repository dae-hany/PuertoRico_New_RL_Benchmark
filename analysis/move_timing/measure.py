"""Per-move compute of SP-PPO-0 and MCTS_b (audit RB-I17), for §VII-F.

SP-PPO-0: wall time of get_action_and_value (greedy) on every decision it
takes in 6 games against two AVAs. MCTS_b (unbounded rollouts, as in the
budget sweep): wall time of one decision at b = 400 and b = 500 on 8
mid-game states (rounds 6-10) taken from the same games. Single process,
one torch/BLAS thread. The server is shared, so the timings are upper bounds.
"""
import copy, json, os, sys, time, statistics as st
sys.path.insert(0, os.getcwd())
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch
torch.set_num_threads(1)
from evaluate import make_env
from agents.ppo_agent import PPOAgent
from agents.action_value_agent import ActionValueAgent
from agents.mcts_agent import MCTSAgent

HERE = os.path.dirname(os.path.abspath(__file__))
CK = "results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt"


def main():
    ppo = PPOAgent(obs_dim=293, action_dim=200); ppo.load_state_dict(torch.load(CK, map_location="cpu")["model_state"]); ppo.eval()
    ppo_times, snaps = [], []
    for g in range(6):
        env = make_env(); env.reset(seed=1000 + g)
        agents = [ppo, ActionValueAgent(seed=g * 10 + 1), ActionValueAgent(seed=g * 10 + 2)]
        for a in agents[1:]:
            if isinstance(a, torch.nn.Module): a.eval()
        steps = 0
        for name in env.agent_iter():
            obs, _, term, trunc, _ = env.last()
            if term or trunc:
                env.step(None); continue
            p = env.unwrapped.agent_name_mapping[name]
            o = torch.as_tensor(obs["observation"], dtype=torch.float32).unsqueeze(0)
            m = torch.as_tensor(obs["action_mask"], dtype=torch.float32).unsqueeze(0)
            if p == 0:
                t0 = time.perf_counter()
                with torch.no_grad():
                    a, *_ = ppo.get_action_and_value(o, m, deterministic=True)
                ppo_times.append(time.perf_counter() - t0)
            else:
                agents[p].set_env(env.unwrapped) if hasattr(agents[p], "set_env") else None
                with torch.no_grad():
                    a, *_ = agents[p].get_action_and_value(o, m)
            if len(snaps) < 8 and steps in (90 + 10 * g, 120 + 10 * g) and int(m.sum()) >= 2:
                snaps.append(copy.deepcopy(env))
            env.step(int(a.item())); steps += 1
    res = {"ppo_ms": {"n": len(ppo_times), "median": 1e3 * st.median(ppo_times),
                      "mean": 1e3 * st.mean(ppo_times), "p95": 1e3 * float(np.percentile(ppo_times, 95))}}
    for b in (400, 500):
        ts = []
        for s in snaps[:8]:
            e = copy.deepcopy(s)
            mc = MCTSAgent(num_simulations=b, max_rollout_depth=None, seed=0)
            obs, *_ = e.last()
            o = torch.as_tensor(obs["observation"], dtype=torch.float32).unsqueeze(0)
            m = torch.as_tensor(obs["action_mask"], dtype=torch.float32).unsqueeze(0)
            mc.set_env(e.unwrapped)
            t0 = time.perf_counter(); mc.get_action_and_value(o, m); ts.append(time.perf_counter() - t0)
        res[f"mcts{b}_s"] = {"n": len(ts), "median": st.median(ts), "mean": st.mean(ts), "min": min(ts), "max": max(ts)}
    res["ratio_median_mcts400_to_ppo"] = res["mcts400_s"]["median"] / (res["ppo_ms"]["median"] / 1e3)
    res["ratio_median_mcts500_to_ppo"] = res["mcts500_s"]["median"] / (res["ppo_ms"]["median"] / 1e3)
    res["load_avg"] = os.getloadavg()
    json.dump(res, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
