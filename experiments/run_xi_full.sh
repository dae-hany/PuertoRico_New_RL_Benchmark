#!/usr/bin/env bash
# Direct measurement of the AOE (main §VII-A): 504 states, K = 48 paired rollouts,
# epsilon-AVA as the reference policy. The official run used the state collection
# of commit 779e74b; the current code collects a different bank from the same seed
# (see results/xi_refcheck_20260916/officialbank_collection.patch to restore it).
# Output: results/xi_full_official/xi_stage3_<timestamp>.json
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
venv/bin/python xi_measure.py --full --stages 3 --n_states 504 --K 48 --seed 0 \
  --out_dir results/xi_full_official
