"""Check independent aggregates from the Docker receipts using only the standard library."""
from pathlib import Path
import json,sys,math,hashlib
r=Path(__file__).resolve().parent
a=r.parent
t=r.parents[2]/'tasks'/a.name
for fname,base in [('freeze',t),('controls',a)]:
    for line in (r/(fname+'.sha256')).read_text().splitlines():
        digest,path=line.split()
        assert hashlib.sha256((base/path).read_bytes()).hexdigest()==digest,path
limits={}
for line in (t/'environment/CONTRACT.md').read_text().split('| Scope |')[-1].splitlines()[2:]:
    group,*cells=[s.strip() for s in line.strip('|').split('|')]
    limits[group]=list(map(float,cells))
axes='inheritance change event call rate recurrence'.split()
def read(name):
    lines=(r/'logs'/f'{name}.log').read_text().splitlines()
    d=json.loads(next(l for l in lines if l.startswith('{"cases":')))
    meta={k:float(v) for k,v in (l.split() for l in lines if l.startswith(('wall_ns ','reward ','peak_bytes ')))}
    d.update(meta)
    d['wall']=d['wall_ns']*1e-9
    return d
def verify(name):
    d=read(name)
    n=864
    cases=d['cases']
    assert len(cases)==894 and d['counts']==dict(total=894,**{'pass':sum(k['ok'] for k in cases),'fail':sum(not k['ok'] for k in cases)})
    assert d['reward']==float(d['counts']['fail']==0)
    if name in ('nop','standalone_bypass'):
        assert 'error' in d and d['reward']==0
        print(name,d['error'])
        return d
    assert 'error' not in d and d['worker_exit']==0 and d['peak_kib']<=524288
    assert all(x['ok'] for x in cases[:n])
    headroom=[]
    for i,(group,ceil) in enumerate(limits.items()):
        data=cases[:n] if i==4 else cases[i*216:i*216+216]
        totals=[sum(v) for v in zip(*(x['totals'] for x in data))]
        for j,axis in enumerate(axes):
            gate=cases[n+i*6+j]
            assert gate['axis']==axis and gate['family']==group
            val=totals[j]/totals[6+int(j>1)]
            if j in [0,1,4,5]: val=math.sqrt(val)
            assert math.isclose(gate['value'],val,rel_tol=1e-12)
            assert gate['limit']==ceil[j] and gate['ok']==(val<=ceil[j])
            margin=100*(1-gate['value']/ceil[j])
            if d['reward'] and not 15<=margin<=24: print(name,'outside',group,axis,margin)
            headroom.append(margin)
    d['margins']=headroom
    d['gates']=cases[n:]
    print(name,d['reward'],round(d['wall'],3),d['peak_kib'],min(headroom),max(headroom),[d['families'][g]['fail'] for g in limits])
    return d
if len(sys.argv)>1:
    for name in sys.argv[1:]: verify(name)
    sys.exit()
oracle=['dev1','dev2','fresh1','fresh2']
negative=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs={k:verify(k) for k in oracle+negative}
archive=read('archive')
assert archive['reward']==1 and archive['counts']['pass']==745
for name in oracle:
    d=runs[name]
    assert d['reward']==1 and min(d['margins'])>=15 and max(d['margins'])<=24
    assert d['wall']<=145
for name in negative:
    assert runs[name]['reward']==0
    if name in negative[:3]:
        assert all(runs[name]['families'][g]['fail']>0 for g in limits)
for name in ['fresh','dev']:
    for key in ['cases','families','counts','margins']:
        assert runs[name+'1'][key]==runs[name+'2'][key]
assert runs['dev1']['cases']!=runs['fresh1']['cases']
table=['| Scope | Loss | Ceiling | Dev | Fresh | Dev room | Fresh room | Strong | R1 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for i,g in enumerate(runs['dev1']['gates']):
    dev,fresh,strong,old=[runs[k]['gates'][i]['value'] for k in ['dev1','fresh1',negative[1],negative[0]]]
    m1,m2=[runs[k]['margins'][i] for k in ['dev1','fresh1']]
    table.append(f"| {g['family']} | {g['axis']} | {g['limit']} | {dev:.8f} | {fresh:.8f} | {m1:.2f}% | {m2:.2f}% | {strong:.8f} | {old:.8f} |")
(r/'table.md').write_text('\n'.join(table)+'\n')
summary=['| Docker run | Passed | Failed | Wall s | Worker KiB | Reward |','|---|---:|---:|---:|---:|---:|']
for name,d in [('archive',archive),*runs.items()]:
    summary.append(f"| {name} | {d['counts']['pass']} | {d['counts']['fail']} | {d['wall']:.3f} | {d.get('peak_kib','—')} | {d['reward']} |")
(r/'summary.md').write_text('\n'.join(summary)+'\n')
margin=[x for k in oracle for x in runs[k]['margins']]
worst=max(runs[k]['wall'] for k in oracle)
meta=json.loads((r/'history/A-STATUS.json').read_text())
status={k:meta[k] for k in ['status','task_id','subdomain','stack','gpu_required','commit_sha','repo_url']}
status.update(round=2,dev_seed=2685419,fresh_seed=int((r/'fresh.seed').read_text()),docker_oracle_runs=4,
    panels_per_suite=864,gates_per_suite=30,wrong_controls_failed=5,strong_baseline_failed_regimes=4,
    r1_winner_reward=0.,r1_archive_reward=1.,minimum_margin_percent=min(margin),maximum_margin_percent=max(margin),
    runtime_headroom_factor=580/worst,slowest_wall_seconds=worst,
    oracle_peak_kib=max(runs[k]['peak_kib'] for k in oracle),receipts='r2/logs',manifest='r2/freeze.sha256')
(r/'status.json').write_text(json.dumps(status,indent=2)+'\n')
print('All receipts, totals, ceilings, repeated results, margins and timing passed.')
