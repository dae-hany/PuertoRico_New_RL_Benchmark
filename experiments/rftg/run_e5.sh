#!/usr/bin/env bash
# E5: training runs, final evaluation and learning curves (PROTOCOL_RFTG.md).
# Launch detached:  setsid nohup bash run_e5.sh > ../../results/rftg/e5.log 2>&1 &
set -u
cd "$(dirname "$0")"
R=../../results/rftg
P=${E5_PARALLEL:-10}
NET=vendor/rftg/network
mkdir -p $R/train $R/eval_final $R/eval_curve

train_one() {   # condition seed_index
  local c=$1 k=$2 out=../../results/rftg/train/c${1}_s${2}
  [ -e "$out/DONE" ] && return 0
  mkdir -p "$out"
  ./build/rftg_train train "$c" $((20266000 + 100 * c + k)) 25000 "$out" 2500 \
      > "$out/stdout.log" 2> "$out/stderr.log" && date '+%F %T' > "$out/DONE"
}
eval_final() {  # label eval_net role_net
  local out=../../results/rftg/eval_final/$1.jsonl
  [ -e "$out" ] && return 0
  ./build/rftg_eval eval "$2" "$3" 20267000 128 0123 > "$out.partial" 2> "$out.err" \
      && mv "$out.partial" "$out"
}
eval_curve() {  # label eval_net role_net
  local out=../../results/rftg/eval_curve/$1.jsonl
  [ -e "$out" ] && return 0
  ./build/rftg_eval eval "$2" "$3" 20268000 64 0 > "$out.partial" 2> "$out.err" \
      && mv "$out.partial" "$out"
}
export -f train_one eval_final eval_curve

echo "$(date '+%F %T') training"
for c in 0 1 2 3; do for k in 0 1 2 3 4 5 6 7; do echo "$c $k"; done; done \
  | xargs -P "$P" -L 1 bash -c 'train_one $0 $1'
missing=0
for c in 0 1 2 3; do for k in 0 1 2 3 4 5 6 7; do
  [ -e "$R/train/c${c}_s${k}/DONE" ] || missing=$((missing + 1)); done; done
echo "$(date '+%F %T') training finished, $missing runs missing"
[ "$missing" -eq 0 ] || exit 1

echo "$(date '+%F %T') final evaluation"
{
  echo "engine $NET/rftg.eval.0.2.net $NET/rftg.role.0.2.net"
  for c in 0 1 2 3; do for k in 0 1 2 3 4 5 6 7; do
    echo "c${c}_s${k} $R/train/c${c}_s${k}/final.eval.net $R/train/c${c}_s${k}/final.role.net"
  done; done
} | xargs -P "$P" -L 1 bash -c 'eval_final $0 $1 $2'

echo "$(date '+%F %T') learning curves"
for c in 0 1 2 3; do for k in 0 1 2 3 4 5 6 7; do
  for g in 02500 05000 07500 10000 12500 15000 17500 20000 22500 25000; do
    d=$R/train/c${c}_s${k}
    echo "c${c}_s${k}_g${g} $d/ckpt_000${g}.eval.net $d/ckpt_000${g}.role.net"
  done; done; done | xargs -P "$P" -L 1 bash -c 'eval_curve $0 $1 $2'

n1=$(ls $R/eval_final/*.jsonl 2>/dev/null | wc -l)
n2=$(ls $R/eval_curve/*.jsonl 2>/dev/null | wc -l)
echo "$(date '+%F %T') evaluation files: $n1 final (33 expected), $n2 curve (320 expected)"
[ "$n1" -eq 33 ] && [ "$n2" -eq 320 ] && date '+%F %T' > $R/DONE
