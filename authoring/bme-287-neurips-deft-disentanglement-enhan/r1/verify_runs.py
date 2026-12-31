"""Check headroom, decoder replay and evidence from the private Docker runs."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent.parent
out=root/'results/r1'
def load(name):
    p=out/name
    d=json.loads((p/'results.json').read_text())
    assert float((p/'reward.txt').read_text())==d['reward']
    return d

def clean_cases(d):
    assert d['families']['contract_and_integrity']['fail']==0
    assert d['families']['resource_budgets']['fail']==0
    cohorts=[c for c in d['cases'] if c['name'].startswith('cohort_')]
    assert len(cohorts)==12
    return cohorts

def summary(d):
    vals=[m['headroom_pct'] for group in d['metrics'].values() for m in group.values()]
    return min(vals),max(vals)

def check(folder):
    d=load(folder)
    assert d['reward']==1 and len(d['metrics'])==5
    wall=float((out/folder/'wall.txt').read_text())
    cases=clean_cases(d)
    assert wall<=150 and d['runtime']['total_prepare_sec']<=60
    assert max(k['elapsed_sec'] for k in cases)<=17.5
    for g in d['metrics']:
        for key,col in d['metrics'][g].items():
            assert col['passed']
            if g!='pooled':
                assert max(c['metrics'][key] for c in cases if c['family']==g)==col['value']
    print(folder,summary(d),wall,d['runtime'])
    return d

if __name__=='__main__':
    assert load('archive')['reward']==1
    for name in ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
        d=load(name)
        cases=clean_cases(d)
        failed={c['family'] for c in cases if not c['passed']}
        print(name,d['reward'],len(failed),d['counts'],d['runtime'])
        assert d['reward']==0 and len(failed)==4
        if name in ('r0_winner','strong_competent_baseline'):
            assert len(d['metrics'])==5
            assert sum(c["passed"] for c in cases)==0 and d["families"]["pooled"]["fail"]==6
    assert load('nop')['metrics']==load('standalone_bypass')['metrics']
    dev=check('oracle')
    for folder in ('repeat/391853','fresh/48031637','repeat/48031637'):
        d=check(folder)
        ref=dev if folder.endswith('391853') else load('fresh/48031637')
        assert d['metrics']==ref['metrics']
        assert [c['metrics'] for c in clean_cases(d)]==[c['metrics'] for c in clean_cases(ref)]
    for d in [dev,load('fresh/48031637')]:
        lo,hi=summary(d)
        assert lo>=15 and hi<=24
