"""Check task freeze, limits, replay, controls, determinism and safety margins."""
from pathlib import Path
from datetime import datetime
from hashlib import sha256
import json,re,ast
a=Path(__file__).resolve().parent
root=a.parents[1]
task=root/'tasks'/a.name
r=a/'results/r1'
def read(f):
    return json.loads(f.read_text())
for line in (r/'task.sha256').read_text().splitlines():
    digest,file=line.split()
    assert sha256((task/file).read_bytes()).hexdigest()==digest, file
for line in (r/'controls.sha256').read_text().splitlines():
    digest,file=line.split()
    assert sha256((a/file).read_bytes()).hexdigest()==digest, file
assert (a/'PUBLIC-HANDOFF.md').read_text().split('```text\n')[1].split('```')[0].splitlines()==(r/'task.sha256').read_text().splitlines()[:10]
assert not any(p.is_symlink() for p in task.rglob('*'))
assert set(p.relative_to(task).as_posix() for p in task.rglob('*') if p.is_file())==set(line.split()[1] for line in (r/'task.sha256').read_text().splitlines())
text=(task/'environment/CONTRACT.md').read_text()
rows=[row.split('|')[1:-1] for row in text.splitlines() if row.startswith('| ') and len(row.split('|'))==9][1:]
public={row[0].strip().lower():list(map(float,row[1:])) for row in rows}
limits=next(ast.literal_eval(s.value) for s in ast.parse((task/'tests/grade.py').read_text()).body
            if isinstance(s,ast.Assign) and getattr(s.targets[0],'id',None)=='limits')
assert public==limits
winner=a/'a-controls/r0_winner'
hist=next(root.glob('synth/harbor-jobs/*115*confo*r0-a1-1798575083/*/verifier'))
assert (hist/'reward.txt').read_text().strip()=='1.0'
original=read(hist/'results.json')
assert original['cases']==read(winner/'round0.json')['cases'] and original['counts']['pass']==444
print('Replay exactly matches all 444 Round 0 cases. Task hashes and all 42 published limits verified.')
oracle=read(r/'oracle1/results.json')['cases']
assert len(oracle)==480 and all(c['pass'] for c in oracle)
runs={}
elapsed=[]
groups=set(limits)-{'pooled'}
for key in ('r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','oracle1','oracle2'):
    d=read(r/key/'results.json')
    assert 'execution' not in d['families']
    log=(r/key/'run.log').read_text()
    t=int(re.search('elapsed_ns=(.*)',log)[1])/1e9
    reward=float((r/key/'reward.txt').read_text())
    assert reward==float(key.startswith('oracle'))
    cases=d['cases']
    if key.startswith('oracle'):
        assert cases==oracle
        elapsed.append(t)
    metrics=[c for c in cases if 'scores' in c]
    if key not in ('standalone_bypass','nop'):
        assert len(metrics)==42 and len(cases)==480
        assert all(c['value']==max(c['scores']) and c['pass']==(c['value']<=c['limit']) for c in metrics)
        for group,ls in limits.items():
            assert [c['limit'] for c in metrics if c['family']==group]==ls
        for axis in range(6):
            vals=[q for c in metrics[axis:-6:6] for q in c['scores']]
            assert len(vals)==12 and abs((sum(q**2 for q in vals)/12)**.5-metrics[-6+axis]['value'])<1e-12
    failed=[c for c in metrics if not c['pass']]
    regimes=sorted(set(c['family'] for c in failed)&groups)
    if key=='r0_winner':
        assert len(failed)==42
    if key=='strong_competent_baseline':
        assert len(regimes)>=4 and len(failed)==d['counts']['fail']
    if key in ('nop','standalone_bypass'):
        assert {c['name'] for c in cases if not c['pass']}=={'alignment.py','decoder.py'}
    stats=dict(reward=reward,seconds=t,peak_bytes=d['peak_bytes'],counts=d['counts'],failed_limits=len(failed),
               pooled_misses=sum(c['family']=='pooled' for c in failed),failed_regimes=regimes,
               hard_misses=d['counts']['fail']-len(failed))
    print(key,stats)
    runs[key]=stats
native={}
for mode in ['oracle','nop']:
    trial=next((a/'harbor'/('r1-final-'+mode)).glob('*/result.json'))
    data=read(trial)
    assert data['exception_info'] is None and data['verifier_result']['rewards']['reward']==int(mode=='oracle')
    verify=data['verifier']
    sec=(datetime.fromisoformat(verify['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(verify['started_at'].replace('Z','+00:00'))).total_seconds()
    if mode=='oracle':
        assert read(trial.parent/'verifier/results.json')['cases']==oracle
        elapsed.append(sec)
    native[mode]=dict(seconds=sec,reward=data['verifier_result']['rewards']['reward'],trial=trial.parent.name)
metrics=[c for c in oracle if 'scores' in c]
slack=[100*(1-c['value']/c['limit']) for c in metrics]
relative=[100*(c['limit']/c['value']-1) for c in metrics]
assert 15<=min(slack) and max(slack)<=24
assert 15<=min(relative) and max(relative)<=24
assert 540/max(elapsed)>=4
summary=dict(runs=runs,harbor=native,min_headroom_pct=min(slack),max_headroom_pct=max(slack),
             runtime_factor=540/max(elapsed),relative_to_value_pct=[min(relative),max(relative)])
(r/'evidence.json').write_text(json.dumps(summary,indent=2)+'\n')
print(native)
print('Headroom',min(slack),max(slack),'vs value',min(relative),max(relative),'runtime factor',540/max(elapsed))
