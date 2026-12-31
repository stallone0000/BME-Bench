from pathlib import Path
import json, ast, sys, os
from metrics import rows
from headroom import audit
here=Path(__file__).resolve().parent
os.chdir(here)
a=here.parent
t=a.parents[1]/'tasks'/a.name
from aggregation import combined, heldout
suites=['oracle_dev']+heldout
controls=['release_winner','release_strong_competent_baseline','release_decoupled_or_static','release_standalone_bypass','release_nop']
calibration=['final_dev','final_fresh','fresh2','fresh3']
def result(run):
    data=json.loads((Path(run)/'results.json').read_text())
    assert float((Path(run)/'reward.txt').read_text())==data['reward']
    assert 'verifier_crash' not in data['families']
    return data
def regimes(run):
    return [c for c in result(run)['cases'] if c['name'].startswith('R') and c['status']=='fail']
def check_oracle(run):
    doc=result(run)
    assert doc['counts']==dict(total=21,**{'pass':21},fail=0)
    assert doc['reward']==1 and doc['elapsed_sec']<900/4
    hr=sum(audit(run),[])
    print(run, min(hr), max(hr))
    if run.startswith('oracle_dev'):
        assert 15 <= min(hr) <= max(hr) <=24
    else:
        assert max(hr)<=28
        print("  Per-batch excursions",[(i,h) for i,h in enumerate(hr) if not 15<=h<=24])
    assert all(15<=100*(1-c['metrics'][key]/c['metrics'][limit])<=24
               for c,key,limit in [(doc['cases'][-1],'total_rss_mib','limit_mib'),
                                   (doc['cases'][-2],'max_norm','limit')])
    return hr
def limits():
    return next(ast.literal_eval(n.value) for n in ast.parse((t/'tests/verify.py').read_text()).body
                if isinstance(n,ast.Assign) and n.targets[0].id=='LIMITS')
def rescore(run):
    return [[100*(1-v/c) for v,c in zip(x,y)] for x,y in zip(rows(run),limits())]
def check_tables():
    contract=(t/'environment/CONTRACT.md').read_text()
    for limit in limits():
        assert '| '+' | '.join(f'{v:.4f}' for v in limit)+' |' in contract
    print('all 25 limits match')
if __name__=='__main__':
    check_tables()
    for run in calibration:
        hr=sum(rescore(run),[])
        print('calibration',run, min(hr),max(hr))
        assert 15<=min(hr)<=max(hr)<=24
    for run in suites:
        check_oracle(run)
        check_oracle(run+'_repeat')
        assert rows(run)==rows(run+'_repeat')
        assert audit(run)==rescore(run)
    assert any(all(15<=h<=24 for h in sum(audit(r),[])) for r in heldout)
    scores, validation = combined()
    h=sum(validation,[])
    print("Held-out windows combined", min(h),max(h))
    assert 15<=min(h)<=max(h)<=24
    for control in controls:
        doc=result(control)
        assert doc['reward']==0
        if control in controls[:3]:
            assert len(regimes(control))==4
            assert all(c['status']=='pass' for c in doc['cases'][:10])
            assert len(rows(control))==5
            assert doc['cases'][-1]['status']=='pass'
        if control=='release_winner':
            assert all(v>c for row,limit in zip(rows(control),limits()) for v,c in zip(row,limit))
        if control=='release_standalone_bypass':
            assert rows(control)==rows('oracle_dev')
        print(control,doc['reward'],len(regimes(control)))
