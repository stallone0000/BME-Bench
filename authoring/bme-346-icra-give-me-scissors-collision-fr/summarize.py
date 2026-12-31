from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
out=[(a/'report_intro.md').read_text()]
def get(name):
    return (a/'logs'/name).read_text()
def val(s,key):
    return re.search('^'+key+' (.+)$',s,re.M)[1]
def arr(s,key):
    return list(map(float,val(s,key).split('[')[1].split(']')[0].split()))
oracle=['dev1','dev2','fresh1','fresh2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for x in ('dev','fresh'):
    assert get(x+'1').split('milliseconds')[0]==get(x+'2').split('milliseconds')[0]
out.extend(['Development seeds 17363–17365. Independent seeds 297912617–297912619. Each pair of oracle runs matched across all printed regime metrics, gap minima and hard checks.','',
'| Run | Reward | Verify seconds | Cgroup peak MiB |','|---|---:|---:|---:|'])
times=[]
for name in oracle+controls:
    x=get(name)
    r=val(x,'reward')
    assert r==('1.0' if name in oracle else '0.0')
    t=int(val(x,'milliseconds'))/1000
    peak=int(val(x,'peak_bytes'))/2**20
    assert peak<3072 and t<120
    if name in oracle: times.append(t)
    out.append(f'| {name} | {r} | {t:.3f} | {peak:.2f} |')
out.extend(['',f'The slowest reference run leaves {600/max(times):.2f}× timeout headroom. Cgroup memory.peak includes the worker, verifier and file cache. GPU usage is zero.','',
'## Oracle margins','',
'Headroom for each upper limit is 100 × (limit − measured) / limit. Worst means the largest three-trial regime mean, independently by column.','',
'| Check | Limit | Development | Margin | Fresh | Margin |','|---|---:|---:|---:|---:|---:|'])
d,f=map(get,['dev1','fresh1'])
names=['Centre mm','TCP mm','Acceleration m/s²','Joint cost rad','Deficit mm']
for k,lim in [('mean',[1.215,61.8,.073,.45,33.5]),('max',[1.47,70.5,.0855,.518,38.5])]:
    for name,b,x,y in zip(names,lim,arr(d,k),arr(f,k)):
        m,n=100*(1-x/b),100*(1-y/b)
        assert 15<=m<=24 and 15<=n<=24
        out.append(f'| {k} {name} | {b} | {x:.8f} | {m:.2f}% | {y:.8f} | {n:.2f}% |')
out.extend(['','Hard invariants across all 36 trials on each suite. The discrete clearance check shows both the excess over the 32 mm floor and the percentage of observed separation that could be lost before failure. Equality and binary checks have no percentage slack.','',
'| Check | Development | Fresh |','|---|---:|---:|'])
for i,name in enumerate(['Inter-arm mm','Arm 0 to obstacles mm','Arm 1 to obstacles mm']):
    x,y=1000*arr(d,'min gap')[i],1000*arr(f,'min gap')[i]
    out.append(f'| {name} | {x:.5f} | {y:.5f} |')
x,y=[100*(min(arr(r,'min gap'))/.032-1) for r in (d,f)]
out.extend([f'| Excess over floor | {x:.2f}% | {y:.2f}% |',
f"| Available clearance loss | {100*x/(100+x):.2f}% | {100*y/(100+y):.2f}% |",
'| Shape, dtype and finite values | 36/36 | 36/36 |',
'| Endpoints, position, speed and acceleration limits | 36/36 | 36/36 |',
'| Maximum combined excess before 1e−7 tolerance | 1.44e−15 | 7.77e−16 |',
'| Hard separation samples passed, three channels | 34,668/34,668 | 34,668/34,668 |',
'| Regimes passing all five ceilings | 12/12 | 12/12 |','',
'## Negative controls on development data','',
'| Control | Integrated interface | Hard checks | Pooled failures | Regimes failing | Reward |',
'|---|---|---|---|---:|---:|',
'| nop | Fail, unimplemented reconstruction | — | — | — | 0.0 |',
'| standalone_bypass | Fail, untouched entry points | — | — | — | 0.0 |',
'| decoupled_or_static | Pass | Fail, overlap | Centre, acceleration, deficit | 12 | 0.0 |',
'| strong_competent_baseline | Pass | Pass | Centre, acceleration | 12 | 0.0 |','',
'| Control | Centre mm | TCP mm | Acceleration m/s² | Joint rad | Deficit mm | Minimum gap mm |',
'|---|---:|---:|---:|---:|---:|---:|'])
for name in controls[2:]:
    r=get(name)
    out.append('| '+name+' | '+' | '.join(f'{v:.8f}' for v in arr(r,'mean')+[1000*min(arr(r,'min gap'))])+' |')
dual=[int(v) for v in re.findall(r'^(\d+) .*failed \[0 2\]',get(controls[3]),re.M)]
assert len(dual)>=4
out.extend(['',f'The strong baseline missed both ceilings in {len(dual)} regimes (zero-based IDs '+', '.join(map(str,dual))+'). It missed the centre ceiling in the other two. A-STATUS counts the stricter dual failure.'])
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Three-view depth calibration and moving obstacle reconstruction','Dual seven-axis forward kinematics and link capsule distances','Joint and TCP trajectory optimization with coupled obstacle and inter-arm avoidance'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(dual))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
