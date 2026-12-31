from pathlib import Path
import json, ast, sys, os
from metrics import rows
from aggregation import combined, heldout
from headroom import audit
here=Path(__file__).resolve().parent
os.chdir(here)
a=here.parent
t=a.parents[1]/'tasks'/a.name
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
    assert doc['reward']==1
    assert doc['elapsed_sec']<900/4
    hr=sum(audit(run),[])
    print(run, min(hr), max(hr))
    if run.startswith('final_dev'):
        assert 15 <= min(hr) <= max(hr) <=24
    else:
        print('  individual departures from 15-24%',[(i,v) for i,v in enumerate(hr) if not 15<=v<=24])
        assert max(hr)<=28
    assert all(15<=100*(1-c['metrics'][key]/c['metrics'][limit])<=24
               for c,key,limit in [(doc['cases'][-1],'total_rss_mib','limit_mib'),
                                   (doc['cases'][-2],'max_norm','limit')])
    return hr
def check_tables():
    contract=(t/'environment/CONTRACT.md').read_text()
    limits=next(ast.literal_eval(n.value) for n in ast.parse((t/'tests/verify.py').read_text()).body
                if isinstance(n,ast.Assign) and n.targets[0].id=='LIMITS')
    for limit in limits:
        assert '| '+' | '.join(f'{v:.4f}' for v in limit)+' |' in contract
    print('all 25 limits match')
if __name__=='__main__':
    check_tables()
    for run in ['final_dev']+heldout:
        check_oracle(run)
        check_oracle(run+'_repeat')
        assert rows(run)==rows(run+'_repeat')
    validation_margins=sum(combined()[1],[])
    print('all held-out windows',min(validation_margins),max(validation_margins))
    assert 15<=min(validation_margins)<=max(validation_margins)<=24
    for control in ('winner_final','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop'):
        doc=result(control)
        assert doc['reward']==0
        if control in ('strong_competent_baseline','winner_final','decoupled_or_static'):
            assert len(regimes(control))==4
            assert all(c['status']=='pass' for c in doc['cases'][:10])
            assert len(rows(control))==5
            assert doc['cases'][-1]['status']=='pass'
        if control=='standalone_bypass':
            assert rows(control)==rows('final_dev')
        print(control,doc['reward'],len(regimes(control)))
