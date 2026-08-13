#!/usr/bin/env bash
# Old-vs-new appendix table: re-evaluate ORIGINAL-submission checkpoints on the
# corrected evaluation protocol (seeded, tie-unified) with their legacy
# absolute observation layout, 2,000 games each, sampling AND greedy
# (PREREGISTRATION.md §3). Sequential; CPU only.
set -u
cd "$(dirname "$0")"
OUT=results/rerun_20260804/legacy_reeval
mkdir -p "$OUT"
PY=venv/bin/python

# name | checkpoint dir | env_mode | obs_mode
TABLE=(
  "ppo_v2|results/ppo_v2|standard|full"
  "ppo_seed1|results/ppo_seed1|standard|full"
  "ppo_seed2|results/ppo_seed2|standard|full"
  "ppo_seed3|results/ppo_seed3|standard|full"
  "ppo_seed4|results/ppo_seed4|standard|full"
  "ppo_fixed_random|results/ppo_fixed_random|standard|full"
  "ppo_partial_obs|results/ppo_partial_obs|standard|self_only"
  "ppo_fixed_random_partial|results/ppo_fixed_random_partial|standard|self_only"
  "abl_seed0|results/aoe_ablation_selfplay_seed0|aoe_ablation|full"
  "abl_seed1|results/aoe_ablation_selfplay_seed1|aoe_ablation|full"
  "abl_seed2|results/aoe_ablation_selfplay_seed2|aoe_ablation|full"
  "abl_seed3|results/aoe_ablation_selfplay_seed3|aoe_ablation|full"
  "abl_seed4|results/aoe_ablation_selfplay_seed4|aoe_ablation|full"
)

rc_all=0
for row in "${TABLE[@]}"; do
  IFS='|' read -r name dir env_mode obs_mode <<< "$row"
  ckpt="$dir/checkpoints/ckpt_final.pt"
  if [ ! -f "$ckpt" ]; then
    echo "[skip] $name — no $ckpt"
    continue
  fi
  for mode in sampled greedy; do
    dest="$OUT/${name}_${mode}"
    if [ -d "$dest" ] && ls "$dest"/eval_*.json > /dev/null 2>&1; then
      echo "[skip] ${name}_${mode} — already evaluated"
      continue
    fi
    mkdir -p "$dest"
    extra=""
    [ "$mode" = "greedy" ] && extra="--eval_greedy"
    echo "[eval] ${name}_${mode}"
    $PY -u evaluate.py --checkpoint "$ckpt" --agents ppo random random \
        --n_games 2000 --seed 0 --legacy_obs --obs_mode "$obs_mode" \
        --env_mode "$env_mode" $extra --out_dir "$dest" \
        > "$dest/stdout.log" 2>&1 || { echo "[FAIL] ${name}_${mode}"; rc_all=1; }
  done
done
echo "legacy reeval complete rc_all=$rc_all"
exit $rc_all
