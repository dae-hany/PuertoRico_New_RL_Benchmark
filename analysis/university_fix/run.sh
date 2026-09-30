#!/bin/bash
# Replays the same decks and seatings with the engine before and after commit
# 47c384e (University colonist on Large Violet Buildings), for the supplementary
# disclosure of that correction (audit GE-I10; the audit's raw data were not kept).
# env/engine.py is unchanged since 47c384e, so the pre-fix tree differs from the
# current code only in that file. Evaluation only; nothing in the repo is modified.
set -e
ROOT=.
M=$ROOT/analysis/university_fix
PY=$ROOT/venv/bin/python
STD=$ROOT/results/rerun_20260804/std_sp_full_s0/checkpoints/ckpt_final.pt
ABL=$ROOT/results/rerun_20260804/abl_sp_full_s0/checkpoints/ckpt_final.pt
cd $M
for v in fixed prefix; do
  rm -rf code_$v && mkdir code_$v
  cp -r $ROOT/env $ROOT/agents $ROOT/configs $ROOT/evaluate.py code_$v/
  find code_$v -name __pycache__ -prune -exec rm -rf {} +
done
git -C $ROOT show 47c384e^:env/engine.py > code_prefix/env/engine.py
git -C $ROOT rev-parse HEAD > COMMIT
COMMON="--rotate_seats --paired_decks --eval_greedy --game_log --device cpu --seed 0 --n_games 996"
job() {  # name version env_mode agents... -- extra args
  local name=$1 v=$2 mode=$3; shift 3
  mkdir -p $M/$v/$name
  ( cd $M/code_$v && OMP_NUM_THREADS=1 $PY -u evaluate.py "$@" $COMMON --env_mode $mode \
      --out_dir $M/$v/$name > $M/$v/$name/log.txt 2>&1 && touch $M/$v/$name/DONE ) &
}
for v in fixed prefix; do
  job sppo0_ava2_std   $v standard     --agents ppo ava ava --checkpoint $STD
  job noaoe_ava2_std   $v standard     --agents ppo ava ava --checkpoint $ABL
  job noaoe_ava2_abl   $v aoe_ablation --agents ppo ava ava --checkpoint $ABL
  job cross_abl        $v aoe_ablation --agents ppo ppo2 ava --checkpoint $STD --checkpoint2 $ABL
done
wait
touch $M/ALL_DONE
