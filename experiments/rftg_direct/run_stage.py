"""Run fixed validation, pilot, or main banks and audit branch invariants."""
import argparse, concurrent.futures, hashlib, json, subprocess, time
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
stamp=lambda:datetime.now(timezone(timedelta(hours=9))).isoformat()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('stage',choices=['validation','pilot','main']);p.add_argument('--binary',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
a=p.parse_args();a.binary=a.binary.resolve()
out=ROOT/'results/rftg_direct'/a.stage
out.mkdir(parents=True,exist_ok=False)
if a.stage=='validation':
    tasks=[(f'seat{s}_order{r}',20267000,8,s,1,r) for s in [0,1] for r in [0,1]]
elif a.stage=='pilot': tasks=[('pilot',20269000,16,-1,0,0)]
else:
    config=json.loads((HERE/'main_config.json').read_text())
    tasks=[(f'batch{i:03}',config['first_seed']+i*config['batch_size'],min(config['batch_size'],config['source_games']-i*config['batch_size']),-1,0,0) for i in range((config['source_games']+config['batch_size']-1)//config['batch_size'])]
protocol=ROOT/'docs'/('PROTOCOL_RFTG_DIRECT.md' if a.stage=='main' else 'PROTOCOL_RFTG_DIRECT_PILOT.md')
meta={'stage':a.stage,'started_at':stamp(),'binary_sha256':sha(a.binary),'protocol_sha256':sha(protocol),'source_hashes':{p.name:sha(p) for p in HERE.glob('*') if p.is_file()},'tasks':tasks,'workers':a.workers,'training':False}
(out/'run_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
def run(task):
    name,first,n,seat,validate,reverse=task
    command=[str(a.binary),str(first),str(n),str(seat),str(validate),str(reverse),'1']
    started=time.monotonic()
    with (out/(name+'.jsonl')).open('w') as stdout,(out/(name+'.stderr')).open('w') as stderr:
        subprocess.run(command,stdout=stdout,stderr=stderr,check=True,timeout=3600)
    return {'name':name,'seconds':time.monotonic()-started,'sha256':sha(out/(name+'.jsonl'))}
began=time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
    runs=[]
    for result in pool.map(run,tasks):
        runs.append(result);print(json.dumps(result),flush=True)
rows=[]
for task in tasks:
    rows.extend(json.loads(l) for l in (out/(task[0]+'.jsonl')).read_text().splitlines())
def rowkey(r): return (r['kind'],r['seed'],r['initial_focal'],r.get('round',-1),r.get('action',-1),r.get('mode',-1),r.get('replica',-1))
if a.stage=='validation':
    forward={rowkey(r):r for t in tasks if t[-1]==0 for r in [json.loads(l) for l in (out/(t[0]+'.jsonl')).read_text().splitlines()]}
    reverse={rowkey(r):r for t in tasks if t[-1]==1 for r in [json.loads(l) for l in (out/(t[0]+'.jsonl')).read_text().splitlines()]}
    assert forward==reverse,'Changing branch order changed results.'
    rows=list(forward.values())
sources={(r['seed'],r['initial_focal']):r for r in rows if r['kind']=='source'}
states={(r['seed'],r['initial_focal'],r['round']):r for r in rows if r['kind']=='state'}
branches={(r['seed'],r['initial_focal'],r['round'],r['action'],r['mode'],r['replica']):r for r in rows if r['kind']=='branch'}
assert len(rows)==len(sources)+len(states)+len(branches),'Duplicate record.'
outcome=['natural_terminal','terminal_round','focal','win','vp','tie_breaker','winners','trace','final_rng','weights']
checks={'branch_families':0,'shared_phase_controls':0,'unchanged_no_placement_controls':0,'original_choice_controls':0,'repeated_standard_controls':0}
for k,state in states.items():
    for action in [3,5]:
        s=branches[(*k,action,0,0)];d=branches[(*k,action,1,0)]
        for r in [s,d]:
            assert r['snapshot_rng']==state['rng'] and r['snapshot_trace']==state['trace']
            assert r['opponent_action']==state['opponent_action'] and r['original_action']==state['original_action']
            assert r['weights']==['381607c64ef8d395']*2
            assert r['requests'] in [0,1]
        assert s['interventions']==s['changed']==0
        assert d['interventions']==int(d['requests']>0 and action!=state['opponent_action'])
        assert d['changed']==int(d['interventions']>0 and d['proposal']!=-1)
        assert s['requests']==d['requests'] and s['proposal']==d['proposal'],'Branches differed before replacement.'
        if state['opponent_action']==action:
            assert all(s[f]==d[f] for f in outcome)
            checks['shared_phase_controls']+=1
        if d['changed']==0:
            assert all(s[f]==d[f] for f in outcome)
            checks['unchanged_no_placement_controls']+=1
        if a.stage=='validation':
            duplicate=branches[(*k,action,0,1)]
            assert all(s[f]==duplicate[f] for f in s if f!='replica')
            checks['repeated_standard_controls']+=1
        checks['branch_families']+=1
    if a.stage=='validation':
        original=branches[(*k,state['original_action'],0,2)];parent=sources[k[:2]]
        for f in ['natural_terminal','vp','tie_breaker','winners','trace','final_rng','weights']: assert original[f]==parent[f],(k,f)
        assert original['terminal_round']==parent['rounds'] and original['focal']==parent['final_focal']
        checks['original_choice_controls']+=1
if a.stage=='validation':
    reference={(r['seed'],r['initial_focal']):r for r in [json.loads(l) for l in (ROOT/'results/rftg/eval_final/engine.jsonl').read_text().splitlines()] if r['mode_id']==0}
    for k,r in sources.items():
        assert all(r[f]==v for f,v in reference[k].items()),k
    checks['released_baseline_matches']=len(sources)
    checks['reverse_order_identical']=True
    assert checks['shared_phase_controls']>0 and checks['unchanged_no_placement_controls']>0
audit={'stage':a.stage,'passed':True,'source_games':len(sources),'states':len(states),'branches':len(branches),'unfinished_branches':sum(not r['natural_terminal'] for r in branches.values()),'checks':checks,'elapsed_seconds':time.monotonic()-began,'completed_at':stamp(),'runs':runs}
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit),flush=True)
