from pathlib import Path
import json, ast, re
a=Path.cwd()
seed=json.loads(Path('seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
verify=(t/'tests/verify.py').read_text()
bounds=[ast.literal_eval(re.search('^'+k+r' = np.array\((.*)\)',verify,re.M)[1]) for k in ('POOL','WORST')]
assert [list(row) for row in zip(*bounds)]==[[float(v) for v in s.split('|')[2:4]] for s in (t/'environment/CONTRACT.md').read_text().splitlines()[-6:]]
names=['Rate','Volume','Flow','Cardiac','Snore','Event']
def log(n):
    text=Path(n+'.log').read_text().splitlines()
    return dict(score=text[-2],peak=int(text[-1]),data={x.split()[0]:list(map(float,x.split()[1:])) for x in text if x.startswith(('pool','worst'))},
        groups=[list(map(float,x.split()[2:])) for x in text if x.startswith('group ')],
        time=next((float(x.split()[-1]) for x in text if x.startswith('clean disagreement')),None))
def misses(x,lim):
    return [k for k,u,v in zip(names,x,lim) if u>v]
runs=['dev.1','dev.2','495201631.1','495201631.2']
checks=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
oracle=[log(s) for s in runs]
controls=[log(s) for s in checks]
for x,y in zip(oracle[::2],oracle[1::2]):
    assert x['groups']==y['groups'] and x['data']==y['data'] and len(x['groups'])==12
assert all(x['score']=='1.0' and x['time']<=120 and x['peak']<3*2**30 for x in oracle)
assert all(x['score']=='0.0' for x in controls)
assert (a/'495201631/verify.py').read_text()==verify.replace('SEED = 18215','SEED = 495201631')
assert (a/'495201631/phantom.py').read_bytes()==(t/'tests/phantom.py').read_bytes()
rows=[]
margins=[]
for label,lim in zip(['pool','worst'],bounds):
    for i,k in enumerate(names):
        u,v=(r['data'][label][i] for r in oracle[::2])
        d,s=[100*(1-x/lim[i]) for x in (u,v)]
        margins.extend([d,s])
        rows.append(f'| {label} | {k} | {lim[i]} | {u:.9f} | {d:.2f}% | {v:.9f} | {s:.2f}% |')
print(*rows,sep='\n')
print(min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
crows=[]
for k,z in zip(checks,controls):
    if not z['groups']:
        crows.append(f'| {k} | 0.0 | unchanged module rejected | – | – |')
        continue
    miss=misses(z['data']['pool'],bounds[0])
    fail=[str(i) for i,q in enumerate(z['groups'],1) if len(misses(q,bounds[1]))>=2]
    assert len(fail)>=4 and len(miss)>=2
    crows.append(f"| {k} | 0.0 | {', '.join(miss)} | {len(fail)} | {', '.join(fail)} |")
details=[]
for i,q in enumerate(controls[-1]['groups'],1):
    details.append('| '+str(i)+' | '+' | '.join(f'{v:.8f}' for v in q)+' | '+', '.join(misses(q,bounds[1]))+' |')
timing=['| '+name+' | '+x['score']+' | '+str(x['time'])+' | '+str(x['peak'])+' |' for name,x in zip(runs,oracle)]
report=Path('report-body.md').read_text()
for k,values in [('METRICS',rows),('CHECKS',crows),('DETAILS',details),('TIMES',timing)]:
    report=report.replace('@@'+k+'@@','\n'.join(values))
report=report.replace('@@HEAD@@',f"{600/max(z['time'] for z in oracle):.1f}").replace('@@IMG@@',Path('image.txt').read_text().strip())
Path('A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Load-varying vibration transmission and multisource force recovery','J-interval timing and flux-to-volume transfer','Five-channel multirate residual feature extraction and gated one-second event inference'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(fail))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
