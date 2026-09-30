#!/usr/bin/env bash
# Training-condition experiment (main §VII-C, Supplementary §10; protocol in
# docs/PROTOCOL_TRAINING_CONDITIONS.md). 5 conditions x 5 seeds, then the
# evaluations used in the paper. About 3 CPU hours per training run.
set -euo pipefail
cd "$(dirname "$0")/../.."
E=experiments/training_conditions
OUT=results/training_conditions
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for cond in standard selector_only nonselector_default ownphase_default random_phase; do
  for seed in 0 1 2 3 4; do
    run="$OUT/train/${cond}_s${seed}"; [ -e "$run/DONE" ] && continue
    mkdir -p "$run"
    venv/bin/python $E/train_conditions.py --condition "$cond" --seed "$seed" --threads 2 \
      --out_dir "$run" > "$run/stdout.log" 2>&1
  done
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# archived policies of the curriculum experiment: the lesion and its controls
venv/bin/python $E/eval_conditions.py --policies $E/policies_archived.json --out $OUT/eval_final --workers 8
# new policies, all modes, against two AVAs
venv/bin/python $E/eval_conditions.py --policies $E/policies_new.json --out $OUT/eval_final --workers 40
# new policies against two copies of SP-PPO-0
venv/bin/python $E/eval_conditions.py --policies $E/policies_new.json --profile champion \
  --settings intact:d1 --out $OUT/eval_champion --workers 40
