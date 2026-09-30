"""Numbers of the 2nd revision that no table or figure script prints (PAPER_MAP.md,
status "gap"). Read-only: every input is an existing result file. Run from the
repository root; writes summary.json next to this file.

Win rates count ties as wins. Wilson intervals are computed over distinct games
when an agent plays two copies of a deterministic agent (DEVIATIONS.md D1).
"""
import csv, glob, json, math, os
import numpy as np
from scipy import stats

R = "results/rerun_20260804"
HERE = os.path.dirname(os.path.abspath(__file__))
out = {}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def last_eval(d):
    return json.load(open(sorted(glob.glob(f"{d}/eval_*.json"))[-1]))


def distinct_focal(pattern, focal_seat_token):
    """Win rate of the token over distinct games (same deck, seat layout, outcome)."""
    seen, n, w = set(), 0, 0
    for f in sorted(glob.glob(pattern)):
        run = os.path.dirname(f)
        for line in open(f):
            g = json.loads(line)
            if g.get("type") != "game":
                continue
            key = (run, g["env_seed"], tuple(g["agents_by_seat"]), tuple(g["total_vp_seat"]), g["ep_steps"])
            if key in seen:
                continue
            seen.add(key); n += 1
            seats = [s for s, t in enumerate(g["agents_by_seat"]) if t == focal_seat_token]
            w += any(s in g["winners_seat"] for s in seats)
    return {"win_rate": round(w / n, 4), "distinct_games": n, "wilson95": wilson(w, n)}


# §VI-D: episode length during training (all 5 seeds per arm)
ep = {}
for arm in ("std", "abl"):
    lens = []
    for s in range(5):
        rows = list(csv.DictReader(open(f"{R}/{arm}_sp_full_s{s}/training_log.csv")))
        lens.append(np.mean([float(r["mean_ep_len"]) for r in rows]))
    ep[arm] = {"mean_ep_len": round(float(np.mean(lens)), 1)}
# same number of transitions per run, so the number of finished games (terminal
# rewards) scales with the inverse episode length ("episodes" in the log is the
# size of the rolling window, not a cumulative count)
ep["terminal_reward_ratio_abl_over_std"] = round(ep["std"]["mean_ep_len"] / ep["abl"]["mean_ep_len"], 3)
out["training_episode_length"] = ep

# §VII-A: details of the official Xi measurement (epsilon-AVA reference)
xi = json.load(open("results/xi_full_official/xi_stage3_20260806_143202.json"))
neg, phases = {}, {}
for r in xi["rows"]:
    neg.setdefault(r["role"], []).extend(r["xi_choice_vp"])
    phases.setdefault(r["role"], []).append(r["nonsel_decisions_real"])
out["xi_choice_negative_share"] = {k: round(float(np.mean(np.array(v) < 0)), 3) for k, v in neg.items()}
out["phases_without_nonselector_decision"] = {k: f"{sum(x == 0 for x in v)}/{len(v)}" for k, v in phases.items()}
cap = np.array(neg["Captain"])
out["captain_xi_choice_vp"] = {"mean": round(float(cap.mean()), 3), "min": round(float(cap.min()), 2), "max": round(float(cap.max()), 2)}

# §VII-C / supp. §10: co-primary endpoint (non-selector Xi_total, win-share scale)
cp = {}
for st, pat in ((1, "results/xi_full/xi_stage1_*.json"), (2, "results/xi_full/xi_stage2_*.json"),
                (3, "results/xi_full_official/xi_stage3_*.json")):
    d = json.load(open(sorted(glob.glob(pat))[-1]))
    v = np.array([x for r in d["rows"] for x in r["xi_total_win"]])
    cp[f"stage{st}"] = {"mean": round(float(v.mean()), 4), "se": round(float(v.std(ddof=1) / math.sqrt(len(v))), 4),
                        "median": float(np.median(v)), "has_source_game_ids": "game" in d["rows"][0]}
out["co_primary_xi_total_by_stage"] = cp

# §VII-B: ladder steps against two AVAs
e1 = json.load(open(f"{R}/e1_mcts_study/summary.json"))
def shard_rate(pat, tok="mcts"):
    w = n = 0
    for f in glob.glob(pat):
        d = json.load(open(f)); i = d["tokens"].index(tok) if "tokens" in d else 0
        w += d["win_rates"][i] * d["n_games"]; n += d["n_games"]
    return {"win_rate": round(w / n, 3), "games": n}
mono = lambda k: {"win_rate": round(e1[k]["win_rates"][e1[k]["tokens"].index("mcts")], 3), "games": e1[k]["n_games"]}
out["ladder_steps_vs_2ava"] = {
    "mcts50": mono("mono50"), "mcts100": shard_rate("results/xi_ladder_rev4/anchors_mcts/sims100_shard*/eval_*.json"),
    "mcts300": shard_rate("results/xi_ladder_rev4/anchors_mcts/sims300_shard*/eval_*.json"), "mcts800": mono("mono800"),
    **{f"ppo_{k}": {"win_rate": round(last_eval(f"results/xi_ladder_rev4/anchors/std_{k}")["win_rates"][0], 3),
                    "games": last_eval(f"results/xi_ladder_rev4/anchors/std_{k}")["n_games"]}
       for k in ("00507904", "01507328", "02506752", "final")}}

# §VII-D: baselines in the standard game (Random and MCTS are stochastic: no duplicate games)
for key, d, tok in (("ava_vs_2random_standard", f"{R}/final_matrix/ava_v_random", 0),
                    ("mcts200_vs_2ava_standard", f"{R}/final_matrix/mcts_v_ava", 0),
                    ("ava_vs_2random_ablation", f"{R}/ablation_anchors/ava_v_random2", 0)):
    e = last_eval(d); p, n = e["win_rates"][tok], e["n_games"]
    out[key] = {"win_rate": round(p, 3), "games": n, "wilson95": wilson(round(p * n), n)}
out["mcts200_vs_2ava_ablation"] = shard_rate(f"{R}/ablation_anchors/mcts_v_ava2/shard_*/eval_*.json")
k = round(out["mcts200_vs_2ava_ablation"]["win_rate"] * out["mcts200_vs_2ava_ablation"]["games"])
out["mcts200_vs_2ava_ablation"]["wilson95"] = wilson(k, out["mcts200_vs_2ava_ablation"]["games"])

# §VII-F: depth comparison at b = 200 (depth 100 = "anchor" cell, unbounded = "d200None")
a, b = e1["anchor"], e1["d200None"]
pa, pb = a["win_rates"][a["tokens"].index("mcts")], b["win_rates"][b["tokens"].index("mcts")]
se = math.sqrt(pa * (1 - pa) / a["n_games"] + pb * (1 - pb) / b["n_games"])
ma, mb = a["vp_margin_a0_minus_a1"], b["vp_margin_a0_minus_a1"]
z = (mb["mean"] - ma["mean"]) / math.sqrt(ma["se"] ** 2 + mb["se"] ** 2)
out["depth_comparison_b200"] = {"mcts_win_depth100": round(pa, 3), "mcts_win_unbounded": round(pb, 3),
                                "diff_unbounded_minus_100": round(pb - pa, 3),
                                "ci95": [round(pb - pa - 1.96 * se, 3), round(pb - pa + 1.96 * se, 3)],
                                "vp_margin_depth100": round(ma["mean"], 2), "vp_margin_unbounded": round(mb["mean"], 2),
                                "vp_margin_p_two_sided": round(float(2 * stats.norm.sf(abs(z))), 3)}

# §VII-F: BR with distinct-game intervals; training failures from the logs
out["br_vs_2sp_ppo_0"] = {f"seed{s}": distinct_focal(f"{R}/br_ft_s{s}/br_gap_eval/games_*.jsonl", "ppo") for s in (0, 1)}
fails = {}
for d in ("br_vs_champion_s0", "br_vs_champion_s1", "br_warm_s0", "br_warm_s1", "br_ft_s0", "br_ft_s1"):
    rows = list(csv.DictReader(open(f"{R}/{d}/training_log.csv")))
    wr = [float(r["win_rate_rolling"]) for r in rows]
    fails[d] = {"transitions": int(rows[-1]["step"]), "first_rolling_win": wr[0], "max_rolling_win": max(wr),
                "last_rolling_win": wr[-1], "lr_first": float(rows[0]["lr"])}
out["br_training_runs"] = fails

# supp. §7: masking
full = [last_eval(f"{R}/std_sp_full_s{s}/eval_common_ava") for s in range(5)]
mask = [last_eval(f"{R}/std_sp_selfonly_s{s}/eval_common_ava") for s in range(5)]
wf, wm = np.array([e["win_rates"][0] for e in full]), np.array([e["win_rates"][0] for e in mask])
marg = lambda es: float(np.mean([e["mean_vp"][0] - (e["mean_vp"][1] + e["mean_vp"][2]) / 2 for e in es]))
sp = math.sqrt((wf.var(ddof=1) + wm.var(ddof=1)) / 2)
out["masking"] = {"full": {"mean": round(float(wf.mean()), 3), "sd": round(float(wf.std(ddof=1)), 3), "vp_margin": round(marg(full), 1)},
                  "masked": {"mean": round(float(wm.mean()), 3), "sd": round(float(wm.std(ddof=1)), 3), "vp_margin": round(marg(mask), 1)},
                  "welch_p": float(stats.ttest_ind(wf, wm, equal_var=False).pvalue),
                  "mann_whitney_p": float(stats.mannwhitneyu(wf, wm, alternative="two-sided").pvalue),
                  "cohens_d_full_minus_masked": round(float((wf.mean() - wm.mean()) / sp), 2),
                  "head_to_head": {"masked_vs_2sp_ppo_0": distinct_focal(f"{R}/c2_headtohead/mask_v_champ2/games_20260810_025056.jsonl", "ppo"),
                                   "sp_ppo_0_vs_2masked": distinct_focal(f"{R}/c2_headtohead/champ_v_mask2/games_20260810_025056.jsonl", "ppo")}}

# supp. §10: transfer policy against scratch standard runs
scr05 = [last_eval(f"{R}/std_sp_full_s{s}/retro_vs_ava/step_00507904")["win_rates"][0] for s in range(5)]
out["transfer"] = {"transfer_0.5M": round(last_eval(f"{R}/transfer_abl2std_s0/retro_vs_ava/step_00507904")["win_rates"][0], 3),
                   "scratch_0.5M_mean": round(float(np.mean(scr05)), 3),
                   "transfer_final_996": round(last_eval(f"{R}/transfer_abl2std_s0/eval_common_ava")["win_rates"][0], 3),
                   "scratch_final_996_mean": round(float(wf.mean()), 3)}

json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
