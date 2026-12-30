"""Recompute RMS and zero-completion bounds from recorded per-scan errors."""
import json, math, hashlib, csv, sys
from pathlib import Path
a=Path(__file__).resolve().parent
e=a/'r2-evidence'
task=a.parents[1]/'tasks'/a.name
axes='Retained Censored Run Windows Change Cohort'.split()
limits={}
for line in (task/'tests/limits').read_text().splitlines():
    k,*vals=line.split()
    for ax,v in zip(axes,vals):
        limits[k,ax]=float(v)
assert len(limits)==42

def load(label):
    base=e/label
    reward=float((base/'reward.txt').read_text())
    rec=json.loads((base/'results.json').read_text())
    c=rec['cases']
    assert c[-1]['family']=='Resources' and c[-1]['passed']
    series=[x['errors'] for x in c if 'errors' in x]
    metrics={(x['family'],x['name']):x for x in c if 'limit' in x}
    errors={}
    if series:
        assert len(series) in (6,30)
        for j,name in enumerate(axes):
            for i in range(6):
                errors[f'R{i+1:02}',name]=math.sqrt(sum(r[j]**2 for r in series[i::6])/5)
            errors['Pooled',name]=math.sqrt(sum(r[j]**2 for r in series)/30)
        key='error' if len(series)==30 else 'lower_bound'
        assert set(metrics)=={k for k,v in errors.items() if len(series)==30 or v>limits[k]}
        for k,x in metrics.items():
            assert abs(x[key]-errors[k])<1e-14 and x['limit']==limits[k]
            assert x['passed']==(errors[k]<=limits[k])
    failed = [k for k,x in metrics.items() if not x['passed']]
    regimes = len({k for k,j in failed if k!='Pooled'})
    result=dict(reward=reward,seconds=c[-1]['seconds'],peak_bytes=c[-1]['peak_bytes'],scans=len(series),
                failed_limits=len(failed),failed_regimes=regimes,checks=rec['counts'])
    print(label,result)
    if reward:
        assert len(c)==76 and all(x['passed'] for x in c)
        margins={k:100*(1-v/limits[k]) for k,v in errors.items()}
        for label2 in ['min','max']:
            k=(min if label2=='min' else max)(margins,key=margins.get)
            print(label2,k,margins[k])
        print('pooled',[round(margins['Pooled',j],4) for j in axes])
    return result,errors,c[:-1]

def summarize():
    labels=['dev1','dev3','valid1','valid2','fresh1','fresh2','r1_winner','strong_competent_baseline',
            'decoupled_or_static','standalone_bypass','nop','uncoupled_recruitment']
    runs,err,checks={}, {}, {}
    for i,k in enumerate(labels):
        runs[k],err[k],checks[k]=load(k)
        assert runs[k]['reward']==float(i<6)
    assert checks['dev1']==checks['dev3'] and checks['valid1']==checks['valid2']
    assert checks['fresh1']==checks['fresh2']
    assert runs['r1_winner']['failed_limits']>0
    assert runs['strong_competent_baseline']['failed_regimes']>=4
    assert runs['uncoupled_recruitment']['failed_regimes']>=4
    for label in ['valid1','valid2','fresh1','fresh2']:
        seedfile='validation.seed' if label.startswith('valid') else 'second.seed'
        for p in (task/'tests').glob('*'):
            body=p.read_text()
            if p.name=='phantom.py':
                body=body.replace('seed = 1297153027','seed = '+(e/seedfile).read_text().strip())
            assert (e/label/'suite'/p.name).read_text()==body
    margins = {label:{k:100*(1-v/limits[k]) for k,v in err[label].items()} for label in ('dev1','valid1','fresh1')}
    values=[v for row in margins.values() for v in row.values()]
    factor=840/max(runs[k]['seconds'] for k in labels[:6])
    print('margin range',min(values),max(values),'runtime',factor)
    with (e/'reductions.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['family','axis','limit','dev','dev_margin_pct','validation','validation_margin_pct','second','second_margin_pct','winner_lower_bound','mean_flow','static_lower_bound','old_routing'])
        for k in limits:
            writer.writerow([*k,limits[k],err['dev1'][k],margins['dev1'][k],err['valid1'][k],margins['valid1'][k],err['fresh1'][k],margins['fresh1'][k],
                              err['r1_winner'][k],err['strong_competent_baseline'][k],err['decoupled_or_static'][k],err['uncoupled_recruitment'][k]])
    assert min(values)>=15 and max(values)<=24 and factor>=4
    status=dict(status='ready_for_b',round=2,task_id=a.name,subdomain='T11_BHI',stack='neuro-signal',
                platform='linux/arm64',commit_sha=json.loads((a/'seed_spec.json').read_text())['head_sha'],
                gpu_required=False,metric_count=42,regimes=6,scans=30,wrong_controls_failed=6,
                strong_baseline_failed_regimes=runs['strong_competent_baseline']['failed_regimes'],
                oracle_results_identical=True,dev_seed=1297153027,validation_seeds=[int((e/f).read_text()) for f in ('validation.seed','second.seed')],
                minimum_headroom_percent=min(values),maximum_headroom_percent=max(values),
                pooled_headroom_percent={k:[v['Pooled',j] for j in axes] for k,v in margins.items()},
                runtime_factor=factor,runs=runs,manifest_sha256=hashlib.sha256((a/'r2-freeze.sha256').read_bytes()).hexdigest())
    (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')

if __name__=='__main__':
    if len(sys.argv)>1:
        for k in sys.argv[1:]:
            load(k)
    else:
        summarize()
