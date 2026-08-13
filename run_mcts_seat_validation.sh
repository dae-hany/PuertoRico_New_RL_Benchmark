#!/usr/bin/env bash
# PPO vs MCTS vs Random with all 6 seatings (seed % 6), 8-way sharded.
# 300 games = 50 per permutation. MCTS costs ~350 s/game single-threaded, so
# this is ~3.5 h wall-clock at 8 shards.
set -u
cd "$(dirname "$0")"
OUT=results/rerun_20260804/seat_validation/ppo_vs_mcts_rotated
mkdir -p "$OUT"
PY=venv/bin/python
STD=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt

declare -a PIDS
# Shard seed offsets are multiples of 6 so every shard covers all 6 seatings.
for i in 0 1 2 3 4 5 6 7; do
  mkdir -p "$OUT/shard_$i"
  nohup $PY -u evaluate.py --agents ppo mcts random \
      --checkpoint "$STD" --n_games 36 --seed $((i * 36)) \
      --mcts_sims 200 --mcts_depth 100 --eval_greedy --rotate_seats \
      --out_dir "$OUT/shard_$i" > "$OUT/shard_$i/stdout.log" 2>&1 &
  PIDS+=("$!")
done

rc=0
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done

$PY - << 'EOF'
import glob, json, math
files = sorted(glob.glob("results/rerun_20260804/seat_validation/ppo_vs_mcts_rotated/shard_*/eval_*.json"))
n = 0; wins = [0.0, 0.0, 0.0]; seat = [0.0, 0.0, 0.0]; ties = 0; vps = [[], [], []]
for f in files:
    r = json.load(open(f)); g = r["n_games"]; n += g; ties += r.get("tie_games", 0)
    for i in range(3):
        wins[i] += r["win_rates"][i] * g
        seat[i] += r["seat_win_rates"][i] * g
        vps[i].append((r["mean_vp"][i], g))

def wilson(w, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = w / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    m = (z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / d
    return (max(0.0, c-m), min(1.0, c+m))

out = {
    "n_games": n, "shards": len(files), "tie_games": ties, "rotate_seats": True,
    "tokens": ["ppo", "mcts", "random"], "mcts_sims": 200, "mcts_depth": 100,
    "win_rates": [wins[i]/n for i in range(3)],
    "win_ci_95": [wilson(round(wins[i]), n) for i in range(3)],
    "seat_win_rates": [seat[i]/n for i in range(3)],
    "mean_vp": [sum(m*g for m, g in vps[i])/n for i in range(3)],
}
path = "results/rerun_20260804/seat_validation/ppo_vs_mcts_rotated/merged.json"
json.dump(out, open(path, "w"), indent=2)
print("MERGED", path)
print(json.dumps(out, indent=2))
EOF
echo "mcts seat validation complete rc=$rc"
exit $rc
