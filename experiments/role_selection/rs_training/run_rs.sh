#!/usr/bin/env bash
# PROTOCOL.md B4-B6. Run from the repository root after PILOT.json is committed.
#   bash run_rs.sh train      start the 24 runs (2 threads each), detached
#   bash run_rs.sh evaluate   after every run has DONE: matches and bank choices
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
M=experiments/role_selection
R=$M/rs_training
PY=venv/bin/python
BUDGET=$($PY -c "import json; print(json.load(open('$R/PILOT.json'))['budget'])")
OPP=$($PY -c "import json; print(json.load(open('$R/PILOT.json'))['opponents'])")
case "$1" in
  train)
    uptime
    mkdir -p $R/runs
    for cond in S D Rnd; do
      for k in 0 1 2 3 4 5 6 7; do
        out=$R/runs/${cond}_s$k
        [ -f $out/DONE ] && continue
        setsid nohup $PY $R/train_rs.py --condition $cond --seed $k --out_dir $out \
            --budget $BUDGET --opponents $OPP --threads 2 > $R/runs/${cond}_s$k.log 2>&1 < /dev/null &
      done
    done
    ;;
  evaluate)
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    for cond in S D Rnd; do for k in 0 1 2 3 4 5 6 7; do
      [ -f $R/runs/${cond}_s$k/DONE ] || { echo "run ${cond}_s$k unfinished"; exit 1; }
    done; done
    $PY $R/make_specs.py
    $PY $M/eval_matches.py --focal $R/focal_rs.json --opponents $R/opponents_rs.json \
        --out $R/eval --workers ${W:-32}
    for bank in e4 confirm; do
      if [ $bank = e4 ]; then B=results/training_conditions/bank; else B=$M/role_choice/results/bank_confirm; fi
      $PY $M/role_choice/record_choices.py --bank $B --policies $R/policies_rs.json \
          --out $M/role_choice/results/choices_$bank.json --workers 16
      $PY $M/role_choice/record_choices.py --bank $B --policies $R/policies_rs_ckpt.json \
          --out $M/role_choice/results/choices_$bank.json --workers 16
    done
    date > $R/EVAL_DONE
    ;;
esac
