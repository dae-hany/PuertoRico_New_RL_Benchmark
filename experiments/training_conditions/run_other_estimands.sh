#!/usr/bin/env bash
# Other estimands of the training-condition protocol (Supplementary §13; protocol
# in docs/PROTOCOL_TRAINING_CONDITIONS.md). Run after run_all.sh. The arguments
# are the defaults recorded in the manifest.json of each result folder.
# E2, E2b, and E4 take CPU hours with many workers; the analyses take seconds.
set -euo pipefail
cd "$(dirname "$0")/../.."
E=experiments/training_conditions
OUT=results/training_conditions
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# E2: bank of 504 role-selection states from 126 games, then the phase branches
# S, A, D1, D0 under epsilon-AVA and the five standard policies of the curriculum
venv/bin/python $E/phase_bank.py
venv/bin/python $E/phase_contrasts.py --workers 28
# E2b (docs/original/DEVIATIONS.ko.md, entry 4): the five new standard policies
# as reference policies, on the same states
venv/bin/python $E/phase_contrasts.py --out $OUT/contrasts_new \
    --references ppo_new_s0,ppo_new_s1,ppo_new_s2,ppo_new_s3,ppo_new_s4 \
    --branches S,A,D1 --workers 80
# E4: the role each final policy selects in every saved state, then the value
# of every legal role in the standard and the selector-solo phase
venv/bin/python $E/role_values.py --choices $E/policies_choice.json
venv/bin/python $E/role_values.py --workers 80
# learning curves of the 25 runs; this needs the intermediate checkpoints,
# which are not included (their game logs are, in $OUT/eval_curve)
# venv/bin/python $E/eval_conditions.py --policies $E/policies_curve.json \
#     --decks 20265000:20265050 --settings intact:d1,nonselector:d1 \
#     --out $OUT/eval_curve --workers 40

# analyses, from the included result files
venv/bin/python $E/analyze_archived_curves.py             # E1
venv/bin/python $E/analyze_contrasts.py                   # E2
venv/bin/python $E/analyze_contrasts.py --new-references  # E2b
venv/bin/python $E/analyze_roles.py                       # E4
# secondary estimands of E3 (mode-wise losses, learning curves), with the four
# unfinished curve games as losses and as wins (docs/DEVIATIONS_REV2.md)
venv/bin/python analysis/protocol_completion/analyze_training_unfinished.py
venv/bin/python analysis/protocol_completion/analyze_training_unfinished.py --unfinished-as-win
