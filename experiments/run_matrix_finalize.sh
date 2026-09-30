#!/usr/bin/env bash
# Finalize the rating table once the 3 MCTS matrix rows land.
# Watches filesystem artifacts only (ops rule: never pgrep patterns).
set -u
cd "$(dirname "$0")/.."
until [ "$(ls results/rerun_20260804/final_matrix/*/eval_*.json 2>/dev/null | wc -l)" -ge 36 ]; do
  sleep 600
done
echo "[matrix-finalize] all 36 rows present $(date '+%F %T')"
venv/bin/python analysis/analyze_matrix.py > results/rerun_20260804/final_matrix/final_report.txt 2>&1
venv/bin/python figures_tables/make_tables.py
echo "MATRIX-FINALIZE-COMPLETE $(date '+%F %T')"
