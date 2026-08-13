#!/usr/bin/env bash
# S2 official: determinized MCTS (sims=200, depth=100) vs 2 Random,
# 200 games = 8 shards x 25 games (PREREGISTRATION.md §3). CPU only.
set -u
cd "$(dirname "$0")"
OUT=results/rerun_20260804/baseline_mcts
mkdir -p "$OUT"
PY=venv/bin/python

declare -a PIDS
for i in 0 1 2 3 4 5 6 7; do
  mkdir -p "$OUT/shard_$i"
  nohup $PY -u evaluate.py --agents mcts random random \
      --n_games 25 --mcts_sims 200 --mcts_depth 100 \
      --seed $((i * 25)) --out_dir "$OUT/shard_$i" \
      > "$OUT/shard_$i/stdout.log" 2>&1 &
  PIDS+=("$!")
done

rc_all=0
for p in "${PIDS[@]}"; do wait "$p" || rc_all=1; done

$PY - << 'EOF'
import glob, json, math

files = sorted(glob.glob("results/rerun_20260804/baseline_mcts/shard_*/eval_*.json"))
wins = [0.0, 0.0, 0.0]; n = 0; ties = 0
vps = [[], [], []]; lens = []
for f in files:
    r = json.load(open(f))
    g = r["n_games"]; n += g
    ties += r.get("tie_games", 0)
    for i in range(3):
        wins[i] += r["win_rates"][i] * g
        vps[i].append((r["mean_vp"][i], g))
    lens.append((r["mean_ep_len"], g))

def wilson(w, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = w / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    m = (z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / d
    return (max(0.0, c-m), min(1.0, c+m))

out = {
    "n_games": n, "shards": len(files), "tie_games": ties,
    "tokens": ["mcts", "random", "random"],
    "mcts_sims": 200, "mcts_depth": 100, "determinized": True,
    "win_rates": [wins[i]/n for i in range(3)],
    "win_ci_95": [wilson(round(wins[i]), n) for i in range(3)],
    "mean_vp": [sum(m*g for m, g in vps[i]) / n for i in range(3)],
    "mean_ep_len": sum(m*g for m, g in lens) / n,
}
path = "results/rerun_20260804/baseline_mcts/merged.json"
json.dump(out, open(path, "w"), indent=2)
print("MERGED", path)
print(json.dumps(out, indent=2))
EOF
echo "mcts anchor complete rc_all=$rc_all"
exit $rc_all
