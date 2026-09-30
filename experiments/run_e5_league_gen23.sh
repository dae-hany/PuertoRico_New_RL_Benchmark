#!/usr/bin/env bash
# E5 league generations 2-3, relaunched 2026-08-08 with PFSP mode 'var'.
# gen1 (mode 'hard') exposed the pathology: (1-p)^2 pinned ~87% of episodes on
# the champion, which is unbeatable from scratch in 1-vs-2, so those games
# returned a constant -1 and carried no gradient. The gen1 agents came out
# strong vs AVA (0.932-0.974) and 0.000 vs the champion pair. f_var = p(1-p)
# spends the budget on matchups whose outcome is still in doubt. (A7 logged.)
set -u
cd "$(dirname "$0")/.."
OUT=results/rerun_20260804/league
PY=venv/bin/python
COMMON="--total_timesteps 5000000 --eval_interval 250000 --eval_episodes 300 --device cuda --env_mode standard --obs_mode full --training_mode league --pfsp_mode var"
CHAMP=results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt
BC=results/bc/bc_ava.pt
POOL="random,ava,ppo:$BC,ppo:$CHAMP"
for s in 0 1 2; do POOL="$POOL,ppo:$OUT/gen1_s${s}/checkpoints/ckpt_final.pt"; done

for gen in 2 3; do
  echo "=== league gen $gen (var) | pool size $(( $(grep -o ',' <<<"$POOL" | wc -l) + 1 )) | $(date '+%F %T') ==="
  declare -a NAMES PIDS; NAMES=(); PIDS=()
  for s in 0 1 2; do
    name="gen${gen}_s${s}"; rm -rf "$OUT/$name"; mkdir -p "$OUT/$name"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$((s % 2)) \
      nohup $PY -u train_ppo.py $COMMON --opponent_pool "$POOL" --seed "$s" \
      --out_dir "$OUT/$name" > "$OUT/$name/stdout.log" 2>&1 &
    NAMES+=("$name"); PIDS+=("$!"); echo "[launch] $name pid=$!"
  done
  for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}"; rc=$?; echo "$rc" > "$OUT/${NAMES[$i]}/exit_code"; echo "[done] ${NAMES[$i]} rc=$rc"
  done
  for s in 0 1 2; do POOL="$POOL,ppo:$OUT/gen${gen}_s${s}/checkpoints/ckpt_final.pt"; done
done
echo "LEAGUE-GEN23-COMPLETE $(date '+%F %T')"
