#!/usr/bin/env bash
# Seat-fairness validation (raised by the first author 2026-08-06).
# Every evaluation so far seated the agent under test in seat 0. This re-runs
# the load-bearing rows with --rotate_seats, which cycles the agent→seat
# assignment over all 6 permutations (seed % 6) and reports per-AGENT win
# rates. Also records seat-level win rates: under rotation those mix all
# agents, so any departure from 1/3 measures seat advantage itself.
set -u
cd "$(dirname "$0")"
OUT=results/rerun_20260804/seat_validation
mkdir -p "$OUT"
PY=venv/bin/python
STD=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt

# Cheap rows first (no MCTS): full 6-permutation coverage at 1,200 games
# = 200 games per permutation.
declare -a NAMES PIDS
launch() {
  local name=$1; shift
  mkdir -p "$OUT/$name"
  # shellcheck disable=SC2086
  nohup $PY -u evaluate.py --rotate_seats --seed 0 --eval_greedy \
      --out_dir "$OUT/$name" "$@" > "$OUT/$name/stdout.log" 2>&1 &
  NAMES+=("$name"); PIDS+=("$!")
  echo "[launch] $name"
}

# 1. Baseline symmetry: three identical Random agents. Any deviation from
#    1/3 per seat is pure seat advantage, independent of any agent.
launch random_symmetry --agents random random random --n_games 3000

# 2. The headline row: PPO vs 2 Random, seats rotated.
launch ppo_vs_random2 --agents ppo random random --n_games 1200 --checkpoint "$STD"

# 3. Strong-opponent row: PPO vs 2 AVA, seats rotated.
launch ppo_vs_ava2 --agents ppo ava ava --n_games 1200 --checkpoint "$STD"

# 4. AVA vs 2 Random (baseline table row), seats rotated.
launch ava_vs_random2 --agents ava random random --n_games 1200

rc=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || { echo "[FAIL] ${NAMES[$i]}"; rc=1; }
done

$PY - << 'EOF'
import glob, json, os
print(f"\n{'row':<18}{'agents':<26}{'n':>6}  per-agent win rates | seat win rates")
for d in sorted(glob.glob("results/rerun_20260804/seat_validation/*/")):
    fs = sorted(glob.glob(d + "eval_*.json"))
    if not fs:
        print(f"{os.path.basename(d.rstrip('/')):<18}MISSING"); continue
    r = json.load(open(fs[-1]))
    wr = "  ".join(f"{t}={w:.3f}" for t, w in zip(r["tokens"], r["win_rates"]))
    sw = " ".join(f"{w:.3f}" for w in r.get("seat_win_rates", []))
    print(f"{os.path.basename(d.rstrip('/')):<18}{' '.join(r['tokens']):<26}{r['n_games']:>6}  {wr} | {sw}")
EOF
echo "seat validation complete rc=$rc"
exit $rc
