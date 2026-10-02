#!/usr/bin/env bash
# PROTOCOL.md A10, steps 3-5. Run from the repository root.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M=experiments/role_selection/role_choice
PY=venv/bin/python
E4=results/training_conditions/bank
uptime
# exploratory bank: D version, common random numbers with E4
$PY $M/run_branch.py --bank $E4 --out $M/results/e4_d1 --branches D1 --K 48 \
    --seed0 20264000 --workers ${W_E4:-40} > $M/results/e4_d1.log 2>&1 &
PID_E4=$!
# confirmatory bank and its three versions
[ -f $M/results/bank_confirm/bank.pkl ] || $PY $M/make_bank.py --workers 32 > $M/results/make_bank.log 2>&1
$PY $M/run_branch.py --bank $M/results/bank_confirm --out $M/results/confirm_values --branches S,A,D1 \
    --K 48 --seed0 20267000 --workers ${W_CONFIRM:-40} > $M/results/confirm_values.log 2>&1 &
PID_CONFIRM=$!
# choices and natural-frequency weights (cheap)
$PY $M/record_choices.py --bank $E4 --policies $M/policies_main.json --out $M/results/choices_e4.json --workers 8
$PY $M/record_choices.py --bank $E4 --policies $M/policies_ckpt.json --out $M/results/choices_e4.json --workers 8
$PY $M/record_choices.py --bank $M/results/bank_confirm --policies $M/policies_main.json --out $M/results/choices_confirm.json --workers 8
$PY $M/record_choices.py --bank $M/results/bank_confirm --policies $M/policies_ckpt.json --out $M/results/choices_confirm.json --workers 8
$PY $M/natural_weights.py
wait $PID_E4
wait $PID_CONFIRM
date > $M/results/STAGE_A_DONE
