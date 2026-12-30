"""Check evidence against the final published criteria and archived trajectory."""
import ast,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name
log=root/'r1'
def read(name):
    d=json.loads((log/name/'results.json').read_text())
    assert float((log/name/'reward.txt').read_text()) == d['reward']
    assert d['counts']['total']==len(d['cases'])
    return d
def replay():
    orig=read('original')
    old=root.parents[1]/'synth/harbor-jobs/bme-sol-bme-190-npjdigitalme-pre-r0-a1-1798612991/bme-190-npjdigitalme-predict-gbm__kaEKGnG/verifier/results.json'
    d=json.loads(old.read_text())
    assert orig['reward']==d['reward']==1
    assert orig['cases'][:-2]==d['cases'][:-2] and len(d['cases'])==144
    print('Archive replay agrees on all 142 non-resource checks.')
def metrics(d):
    return {c['name']:c['metrics'] for c in d['cases'] if c['family'].startswith(('pooled_', 'regime_'))}
def rows(d):
    return [c['metrics'] for c in d['cases'] if c['family']=='per_pair_safeguards_and_exact_plans']
def headroom(d):
    return [100*(1-v['mean']/v['limit']) for v in metrics(d).values()]
def check():
    replay()
    for manifest,base in [('winner.sha256',root),('private.sha256',t)]:
        for line in (log/manifest).read_text().splitlines():
            expected,file=line.split()
            assert hashlib.sha256((base/file).read_bytes()).hexdigest()==expected
    truth=(log/'truth.log').read_text().splitlines()
    assert len(truth)==2
    for line in truth:
        seed,n,lo,hi,rt=map(float,line.split())
        assert n==160 and .45<=lo<=hi<=2.25 and rt<=.045
    caps=ast.literal_eval((log/'caps.txt').read_text())
    doc=(t/'environment/CONTRACT.md').read_text()
    for scope,v in caps.items():
        assert '| '+scope.title()+' | '+' | '.join(map(str,v))+' |' in doc
    for i,cap in enumerate(caps['pooled']):
        assert cap < sum(row[i] for k,row in caps.items() if k!='pooled')/4
    for s in ['dev1','dev2','fresh1','fresh2','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
        d=read(s)
        assert d['counts']['total']==200
        assert len(rows(d))==160
        m=metrics(d)
        assert [v['limit'] for v in m.values()]==[item for row in caps.values() for item in row]
        print(s,d['reward'],d['elapsed_sec'],d['counts'])
        if s in ['dev1','dev2','fresh1','fresh2']:
            assert d['reward']==1 and d['elapsed_sec']*4<=600
            assert read(s[:-1]+'1')['cases'][:-2]==d['cases'][:-2]
            a=headroom(d)
            print('all 20 margins',min(a),max(a))
            pairs=rows(d)
            assert min(row['min_j'] for row in pairs) >= .45/.85
            for k,limit in [('max_j',2.25), ('max_abs_disp_mm',25), ('round_trip_mm',.045), ('cov_max_diff',.045)]:
                assert max(row[k] for row in pairs)<=.85*limit
            assert len(a)==20 and min(a)>=15 and max(a)<=24
        else:
            assert d['reward']==0
            assert all(v['fail'] for k,v in d['families'].items() if k.startswith('regime_'))
            assert not d['families']['resource_and_budget_checks']['fail']
    print('All checks passed.')
if __name__=='__main__':
    check()
