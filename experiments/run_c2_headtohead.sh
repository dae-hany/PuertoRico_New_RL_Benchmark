#!/usr/bin/env bash
# C2 follow-up (exploratory, logged in A7): is the opponent-masked policy
# genuinely stronger, or only stronger against the fixed heuristic it was
# scored on? Masking is a property of the observer, so both policies can meet
# in one game with their own observation modes.
set -u
cd "$(dirname "$0")/.."
R=results/rerun_20260804
MASK=$R/std_sp_selfonly_s0/checkpoints/ckpt_final.pt
CH=$R/std_sp_full_s0/checkpoints/ckpt_final.pt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run () { # name focal_ckpt other_ckpt obs_spec
  d=$R/c2_headtohead/$1; mkdir -p "$d"
  venv/bin/python -u evaluate.py --agents ppo ppo2 ppo2 --checkpoint "$2" \
    --checkpoint2 "$3" --obs_mode "$4" --n_games 996 --seed 0 --rotate_seats \
    --paired_decks --eval_greedy --game_log --device cpu --out_dir "$d" \
    > "$d/stdout.log" 2>&1 &
}
run mask_v_champ2 "$MASK" "$CH" "self_only,full,full"
run champ_v_mask2 "$CH" "$MASK" "full,self_only,self_only"
wait
echo "C2-HEADTOHEAD-COMPLETE $(date '+%F %T')"
