#!/usr/bin/env bash
# When the ablation-environment anchors finish, merge the shards and emit the
# LaTeX table the response letter references (tab:ablanchor).
set -u
cd "$(dirname "$0")"
until grep -q "ABLATION-ANCHORS-COMPLETE" results/rerun_20260804/ablation_anchors.log 2>/dev/null; do sleep 300; done
venv/bin/python - <<'PY'
import json, glob, math
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h, c+h
rows=[]
w=n=0
for f in glob.glob('results/rerun_20260804/ablation_anchors/mcts_v_ava2/shard_*/eval_*.json'):
    r=json.load(open(f)); w+=r['win_rates'][0]*r['n_games']; n+=r['n_games']
if n: rows.append(("MCTS (sims 200, depth 100) vs.\\ two AVA", w/n, n))
f=sorted(glob.glob('results/rerun_20260804/ablation_anchors/ava_v_random2/eval_*.json'))
if f:
    r=json.load(open(f[-1])); rows.append(("AVA vs.\\ two Random", r['win_rates'][0], r['n_games']))
body="\n".join(f"{lab} & {p:.3f} & [{wilson(round(p*nn),nn)[0]:.3f}, {wilson(round(p*nn),nn)[1]:.3f}] & {nn} \\\\"
               for lab,p,nn in rows)
tex = ("\\begin{table}[htbp]\n\\centering\\small\n\\caption{Baselines evaluated INSIDE the "
       "within-phase AOE ablation environment (Protocol v2), in response to R3-1.}\n"
       "\\label{tab:ablanchor}\n\\begin{tabular}{lccc}\n\\toprule\n"
       "Anchor (in ablation environment) & Win rate & 95\\% CI & $n$ \\\\\n\\midrule\n"
       + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
open('paper/tab_ablanchor.tex','w').write(tex)
print(tex)
PY
echo "ANCHOR-TABLE-WRITTEN $(date '+%F %T')"
