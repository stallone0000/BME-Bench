from pathlib import Path
import json,sys
base=Path('results/r3')
def get(n):
    d=base/('v3_'+n)
    x=json.loads((d/'results.json').read_text())
    return dict(x,seconds=float((d/'seconds').read_text()),reward=float((d/'reward.txt').read_text()))
def metrics(x):return {(c['family'],c['name']):c for c in x['cases'] if 'value' in c}
def margin(c):return 100*(1-c['value']/c['limit'])
def detail(x):
    m=metrics(x)
    return {kind+'_'+a:min(margin(c) for (s,k),c in m.items() if k==a and (s=='pooled')==(kind=='pooled')) for kind in ['pooled','worst'] for a in ['field','erased','gain','weights']}
if sys.argv[1:]:
    for n in sys.argv[1:]:
        x=get(n)
        print(n,detail(x))
        print([(k,margin(c)) for k,c in metrics(x).items() if margin(c)<18])
    quit()
runs=['dev1','dev2','fresh1','fresh2']
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline winner'.split()
data={n:get(n) for n in runs+controls}
dev,fresh=data['dev1'],data['fresh1']
for a,b in zip(runs[::2],runs[1::2]):
    assert data[a]['cases']==data[b]['cases']
for n in runs:
    x=data[n]
    assert x['counts']['pass']==129 and x['reward']==1 and x['seconds']<=120
    assert len(metrics(x))==52 and min(detail(x).values())>=15
    assert max(detail(x).values())<=28
report=Path('intro_r3.md').read_text()
report+="""
## Docker receipts

| Run | Reward | Passed | Failed | Attempted | Numerical failures | Confident sign failures / tested | Seconds | Peak sampled bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for name,x in data.items():
    c=x['counts']
    signs=[i for i in x['cases'] if abs(i.get('M',0))>=3]
    failed=sum(not i['pass'] for i in signs)
    numeric=sum(not i['pass'] for i in metrics(x).values())
    report+=f"| {name} | {x['reward']} | {c['pass']} | {c['fail']} | {c['total']} | {numeric} | {failed} / {len(signs)} | {x['seconds']:.3f} | {x['peak_bytes']} |\n"
report+="""
All 129 case records match exactly within each oracle pair. Five source checks precede the 72 window checks and 52 limits. Each completed window requires physical consistency, chronological alignment, both encoder traces, pooling, logits and decision integrity. Early exits count only attempted checks. Binary checks have no percentage allowance.

## Fidelity

Headroom is 100 × (1 − score / ceiling). Each pooled score and the largest normalized session error on each axis are binding. Easier subjects have extra clearance under the shared group ceilings. Values below are rounded only for display.

| Binding check | Development % | Fresh % |
|---|---:|---:|
"""
for k,v in detail(dev).items():report+=f'| {k} | {v:.3f} | {detail(fresh)[k]:.3f} |\n'
report+="""
| Subject | Axis | Ceiling | Development | Margin % | Fresh | Margin % | Weighted | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---:|
"""
strong=data['strong_competent_baseline']
for key,c in metrics(dev).items():
    f=metrics(fresh)[key]
    assert f['limit']==c['limit']
    report+=f"| {key[0]} | {key[1]} | {c['limit']} | {c['value']:.9g} | {margin(c):.3f} | {f['value']:.9g} | {margin(f):.3f} | {metrics(strong)[key]['value']:.9g} | {metrics(data['winner'])[key]['value']:.9g} |\n"
bad={s:[k for (r,k),c in metrics(strong).items() if s==r and not c['pass']] for s in dev['families'] if s not in ('source','pooled')}
assert sum(len(v)>=2 for v in bad.values())>=4
assert all(data[n]['reward']==0 for n in controls)
report+='\n## Weighted optimizer failures by session\n\n'+'\n'.join('- '+s+' — '+', '.join(v) for s,v in bad.items())+'\n'
Path('A-REPORT.md').write_text(report)
p=Path('A-STATUS.json')
old=json.loads(p.read_text())
status={k:old[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha','real_system_mechanisms')}
status.update(status='ready_for_b',round=3,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(bool(v) for v in bad.values()),oracle_checks=129,oracle_runs=4,oracle_reward=1.0,identical_cases=True,evidence='results/r3',peak_sampled_bytes=max(data[n]['peak_bytes'] for n in runs),slowest_oracle_verifier_seconds=max(data[n]['seconds'] for n in runs),controls={n:data[n]['reward'] for n in controls},headroom_percent=dict(dev=detail(dev),fresh=detail(fresh)),network_mode='no-network')
p.write_text(json.dumps(status,indent=2)+'\n')
