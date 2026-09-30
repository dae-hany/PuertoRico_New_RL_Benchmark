#!/usr/bin/env bash
# E1 — MCTS truncation/budget study (PREREG addendum A1, locked db7d77e).
# All cells: Protocol v2 (rotate + paired decks + greedy + game_log), n=300
# (band/monotonicity cells n=144), third seat AVA, champion = std s0 final.
# Sharding is in DECK units: shard --seed = deck offset, --n_games = decks*6.
# Jobs run longest-first through xargs -P $CAP; BLAS threads pinned to 1.
set -u
cd "$(dirname "$0")/.."
PY=venv/bin/python
STD=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt
OUT=results/rerun_20260804/e1_mcts_study
CAP=${E1_CAP:-60}
JOBS="$OUT/jobs.txt"
mkdir -p "$OUT"
: > "$JOBS"

V2="--rotate_seats --paired_decks --eval_greedy --game_log --device cpu"
V2S="--rotate_seats --paired_decks --game_log --device cpu"   # sampled-policy cell

# emit CELL SHARDS: name, shards, decks_per_shard, extra evaluate.py args...
emit() {
  local name=$1 shards=$2 dps=$3; shift 3
  for ((k=0; k<shards; k++)); do
    local d="$OUT/$name/shard_$k"
    echo "mkdir -p $d && $PY -u evaluate.py $* --seed $((k * dps)) --n_games $((dps * 6)) --out_dir $d > $d/stdout.log 2>&1" >> "$JOBS"
  done
}

A="--agents ppo mcts ava --checkpoint $STD"
M="--agents mcts ava ava"

# ── Order: headline short/medium cells FIRST (results tonight), the two
# 800-sims cells LAST (they dominate wall time either way; this ordering
# cuts total wall vs longest-first because the 74 12-h jobs would otherwise
# monopolize every slot for their entire first round).
emit anchor       10 5 $A --mcts_sims 200 --mcts_depth 100 $V2        # ~2.9h
emit d200         25 2 $A --mcts_sims 200 --mcts_depth 200 $V2        # ~2.3h
emit d200None     25 2 $A --mcts_sims 200 --mcts_depth 0 $V2          # ~6h
emit b50_dNone    10 5 $A --mcts_sims 50  --mcts_depth 0 $V2          # ~3.7h
emit b100_dNone   25 2 $A --mcts_sims 100 --mcts_depth 0 $V2          # ~3h
emit leaf_margin  10 5 $A --mcts_sims 200 --mcts_depth 100 --mcts_leaf margin $V2
emit leaf_avah    10 5 $A --mcts_sims 200 --mcts_depth 100 --mcts_leaf avah $V2
emit pimc5        10 5 $A --mcts_sims 200 --mcts_depth 100 --mcts_dets 5 $V2
emit sampled      10 5 $A --mcts_sims 200 --mcts_depth 100 $V2S
for s in 1 2 3 4; do
  emit "band_s$s"  6 4 --agents ppo mcts ava \
      --checkpoint "results/rerun_20260804/std_sp_full_s$s/checkpoints/ckpt_final.pt" \
      --mcts_sims 200 --mcts_depth 100 $V2
done
emit mono50        6 4 $M --mcts_sims 50 --mcts_depth 0 $V2
emit b800_dNone   50 1 $A --mcts_sims 800 --mcts_depth 0 $V2          # ~12h/shard
emit mono800      24 1 $M --mcts_sims 800 --mcts_depth 0 $V2          # ~12h/shard

N=$(wc -l < "$JOBS")
echo "E1 queue: $N shard jobs, concurrency $CAP (launched $(date '+%F %T'))"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
xargs -P "$CAP" -I{} -a "$JOBS" bash -c '{}'
echo "E1 queue complete ($(date '+%F %T'))"
