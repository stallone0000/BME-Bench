"""Reconcile both repeated suites, the pre-repair receipt and wrong controls."""
from audit import *
from scores import *
from itertools import combinations
suites={'dev':20261230}
for s in ('fresh','compound'):
    suites[s]=int((root/(s+'.seed')).read_text())
for a1,a2 in combinations(suites.values(),2):
    assert abs(a1-a2)>503
before=load('harbor-before')
assert [c['name'] for c in before['cases'] if not c['pass']]==['peak_rss_le_384mib']
runs={}
for suite in suites:
    for num in '12':
        name=suite+num
        r=runs[name]=check(name)
        assert r['reward']==1 and r['counts']['pass']==88
        assert data(r)['protected_kernels_executed_once_each']['total_evals']==31
    assert runs[suite+'1']['cases'][:-2]==runs[suite+'2']['cases'][:-2]
    print(suite, 'identical for all checks except resource measurements')
x,y=cohorts(before),cohorts(runs['dev1'])
delta=max(abs(x[k][m]-y[k][m]) for k in x for m in metrics)
print('Maximum change from archived Harbor per-cohort RMSE',delta)
assert delta<1e-12
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','r0_winner']
for name in controls:
    r = runs[name] = load(name)
    assert r['reward']==0 and r['families']['resource_budget']['pass']==2
    print(name,r['counts'])
    if name=='nop':
        assert 'NotImplementedError' in (root/'nop.log').read_text()
    elif name=='standalone_bypass':
        assert '(36, 2, 6)' in (root/'standalone_bypass.log').read_text()
        assert any(c['name']=='protected_bytes_bridge' and not c['pass'] for c in r['cases'])
    else:
        check(name)
        assert r['counts']['total']==88 and r['families']['integrity_and_engine']['pass']==7
        assert r['families']['mathematical_invariances']['fail']==0
        bad=[g for g,f in r['families'].items() if g.startswith('regime_') and f['fail']>=2]
        print(name,'at least two axes failed in',len(bad),'regimes')
        assert len(bad)>=4
from hashlib import sha256
for line in (root/'controls.sha256').read_text().splitlines():
    h,fn=line.split()
    assert sha256((root/fn).read_bytes()).hexdigest()==h
runs['affinity']=check('affinity')
assert runs['affinity']['cases'][:-2]==runs['fresh1']['cases'][:-2]
assert runs['affinity']['reward']==1
