"""Paired, source-game-clustered analysis of conditional RftG outcomes.

NumPy is the only external dependency. No partial-game winner is used.
All estimates weight eligible candidate-state pairs (or eligible rank states)
equally; a bootstrap resamples whole source games and recomputes the ratio.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METRICS = [
    'selector_difference', 'opponent_difference', 'develop_difference',
    'settle_difference', 'win_changed', 'placement_changed', 'vp_margin_difference',
    'strict_reversal', 'conditional_choice_loss',
]


def win_bounds(row, opponent=False):
    if not row['natural_terminal']:
        return 0., 1.
    value = row['winners'][1-row['focal']] if opponent else row['win']
    return float(value), float(value)


def analyze(stage, replicates=20000):
    folder = ROOT/'results/rftg_direct'/stage
    audit = json.loads((folder/'audit.json').read_text())
    assert audit['passed']
    manifest = json.loads((folder/'run_manifest.json').read_text())
    rows = []
    for task in manifest['tasks']:
        file = folder/(task[0]+'.jsonl')
        expected = next(r['sha256'] for r in audit['runs'] if r['name']==task[0])
        assert hashlib.sha256(file.read_bytes()).hexdigest() == expected
        rows += [json.loads(line) for line in file.read_text().splitlines()]
    sources = {r['seed']: r for r in rows if r['kind']=='source'}
    assert len(sources) == audit['source_games']
    seeds = sorted(sources)
    seed_index = {s:i for i,s in enumerate(seeds)}
    states = [r for r in rows if r['kind']=='state']
    branches = {(r['seed'],r['round'],r['action'],r['mode']):r
                for r in rows if r['kind']=='branch'}
    # Each metric stores a numerator lower bound, upper bound and denominator.
    cluster = np.zeros((len(seeds), len(METRICS), 3), dtype=np.float64)
    counts = dict(source_games=len(seeds), states=len(states), branches=len(branches),
                  source_unfinished=sum(not r['natural_terminal'] for r in sources.values()),
                  branch_unfinished=sum(not r['natural_terminal'] for r in branches.values()),
                  eligible_pairs=0, completed_pairs=0, changed_placements=0,
                  shared_pairs=0, rank_states=0, rank_resolved=0, strict_reversals=0,
                  selector_win_up=0, selector_win_down=0, rank_best_sets_changed=0)
    phase_counts = {str(a): dict(pairs=0, completed=0, changed=0, up=0, down=0) for a in [3,5]}
    by_round = {str(r):0 for r in [3,6,9,12]}
    examples = []

    def add(seed, name, lower, upper=None):
        if upper is None: upper = lower
        assert lower <= upper
        cluster[seed_index[seed], METRICS.index(name)] += [lower, upper, 1]

    for state in states:
        seed, round_no = state['seed'], state['round']
        by_round[str(round_no)] += 1
        family = {(a,m): branches[(seed,round_no,a,m)] for a in [3,5] for m in [0,1]}
        for action in [3,5]:
            s,d = family[action,0],family[action,1]
            if action == state['opponent_action']:
                counts['shared_pairs'] += 1
                continue
            counts['eligible_pairs'] += 1
            pc = phase_counts[str(action)]
            pc['pairs'] += 1
            counts['changed_placements'] += d['changed']; pc['changed'] += d['changed']
            add(seed,'placement_changed',d['changed'])
            sl,su = win_bounds(s); dl,du = win_bounds(d)
            add(seed,'selector_difference',sl-du,su-dl)
            add(seed,'develop_difference' if action==3 else 'settle_difference',sl-du,su-dl)
            ol,ou = win_bounds(s,True); pl,pu = win_bounds(d,True)
            add(seed,'opponent_difference',ol-pu,ou-pl)
            complete = s['natural_terminal'] and d['natural_terminal']
            if complete:
                counts['completed_pairs'] += 1; pc['completed'] += 1
                counts['selector_win_up'] += sl>dl; counts['selector_win_down'] += sl<dl
                pc['up'] += sl>dl; pc['down'] += sl<dl
                add(seed,'win_changed',int(sl!=dl))
                margin = lambda r: r['vp'][r['focal']]-r['vp'][1-r['focal']]
                add(seed,'vp_margin_difference',margin(s)-margin(d))
            else:
                add(seed,'win_changed',0.,1.)
        # Both candidate phases must be granted solely by the focal selector.
        if state['opponent_action'] not in [3,5]:
            counts['rank_states'] += 1
            if all(r['natural_terminal'] for r in family.values()):
                counts['rank_resolved'] += 1
                sv = np.array([family[a,0]['win'] for a in [3,5]])
                dv = np.array([family[a,1]['win'] for a in [3,5]])
                sb,db = sv==max(sv), dv==max(dv)
                strict = int(not np.any(sb & db))
                counts['strict_reversals'] += strict
                counts['rank_best_sets_changed'] += int(np.any(sb!=db))
                add(seed,'strict_reversal',strict)
                add(seed,'conditional_choice_loss',float(max(sv)-np.mean(sv[db])))
                if strict and len(examples)<3:
                    examples.append(dict(seed=seed,round=round_no,opponent_action=state['opponent_action'],
                                         S=sv.tolist(),D=dv.tolist()))
            else:
                add(seed,'strict_reversal',0.,1.)
                add(seed,'conditional_choice_loss',0.,1.)

    total = cluster.sum(axis=0)
    rng = np.random.default_rng(20261004)
    boot = np.empty((replicates,len(METRICS),2))
    for start in range(0,replicates,100):
        n = min(100,replicates-start)
        ix = rng.integers(0,len(seeds),size=(n,len(seeds)))
        sums = cluster[ix].sum(axis=1)
        boot[start:start+n] = sums[:,:,:2]/sums[:,:,2,None]
    metrics = {}
    for k,name in enumerate(METRICS):
        estimates = total[k,:2]/total[k,2]
        metrics[name] = dict(bounds=estimates.tolist(),denominator=int(total[k,2]),
                            outer95=[float(np.quantile(boot[:,k,0],.025)),float(np.quantile(boot[:,k,1],.975))])
    # Pilot precision planning: cluster ratio influence, conservative over bounds.
    k=METRICS.index('selector_difference')
    sd = max(float(np.std((cluster[:,k,j]-metrics['selector_difference']['bounds'][j]*cluster[:,k,2])/
                          np.mean(cluster[:,k,2]),ddof=1)) for j in [0,1])
    output = dict(stage=stage,bootstrap_replicates=replicates,bootstrap_seed=20261004,
                  resampling_unit='source_game',weighting='equal eligible candidate-state pairs; equal eligible rank states',
                  counts=counts,phase_counts=phase_counts,states_by_round=by_round,metrics=metrics,
                  pilot_cluster_influence_sd=sd,first_strict_reversal_examples=examples,
                  partial_game_winners_used=False)
    (folder/'analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    # Compact human-readable, script-generated table; percentages are percentage points for differences.
    lines = ['# Direct RftG measurement: '+stage,'',json.dumps(counts,indent=2),'',
             '| Quantity | Estimate or bounds | Outer 95% interval | Denominator |',
             '|---|---:|---:|---:|']
    for name,m in metrics.items():
        scale = 1 if name=='vp_margin_difference' else 100
        unit = ' VP' if scale==1 else '%'
        bounds = [x*scale for x in m['bounds']]
        point = f'{bounds[0]:.2f}' if bounds[0]==bounds[1] else f'[{bounds[0]:.2f}, {bounds[1]:.2f}]'
        lo,hi = [x*scale for x in m['outer95']]
        lines.append(f'| {name} | {point}{unit} | [{lo:.2f}, {hi:.2f}]{unit} | {m["denominator"]} |')
    (folder/'summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(output,indent=2))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['pilot','main'])
    parser.add_argument('--replicates',type=int,default=20000)
    args=parser.parse_args();analyze(args.stage,args.replicates)
