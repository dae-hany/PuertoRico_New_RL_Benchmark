"""Generate Supplementary Table S35 from the frozen main analysis."""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get('TAB_OUT',ROOT/'figures_tables/output'))
OUT.mkdir(parents=True,exist_ok=True)
data=json.loads((ROOT/'results/rftg_direct/main/analysis.json').read_text())
labels=[('selector_difference','Selector win: S minus D'),
        ('opponent_difference','Opponent win: S minus D'),
        ('develop_difference','Selector win: Develop'),
        ('settle_difference','Selector win: Settle'),
        ('win_changed','Selector win indicator changes'),
        ('placement_changed','Opponent placement changes'),
        ('strict_reversal','Strict candidate reversal'),
        ('conditional_choice_loss','Conditional choice loss'),
        ('vp_margin_difference','VP margin: S minus D')]
lines=[r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',
       r'Quantity & Estimate / bounds & Outer 95\% interval & $n$ \\',r'\midrule']
for key,label in labels:
    m=data['metrics'][key];scale=1 if key=='vp_margin_difference' else 100
    lo,hi=[x*scale for x in m['bounds']]
    point=f'{lo:.2f}' if lo==hi else f'[{lo:.2f}, {hi:.2f}]'
    cl,cu=[x*scale for x in m['outer95']]
    lines.append(f'{label} & ${point}$ & $[{cl:.2f}, {cu:.2f}]$ & {m["denominator"]:,} '+r'\\')
lines.extend([r'\bottomrule',r'\end{tabular}'])
(OUT/'tab_rftg_direct.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Generated Table S35:',OUT/'tab_rftg_direct.tex')
