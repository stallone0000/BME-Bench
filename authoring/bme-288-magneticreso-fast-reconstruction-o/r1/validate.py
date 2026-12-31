"""Check logged rewards, public limits, full-precision margins, and replay."""
import ast
import json
from pathlib import Path
a=Path(__file__).resolve().parent.parent
t=a.parents[1]/"tasks"/a.name
limits=json.loads((a/"r1/limits.json").read_text())
contract=(t/"environment/CONTRACT.md").read_text()
constants={node.targets[0].id:ast.literal_eval(node.value)
 for node in ast.parse((t/"tests/verify_suite.py").read_text()).body
 if isinstance(node,ast.Assign) and node.targets[0].id in ("POOLED_CEILINGS","REGIME_CEILINGS")}
axes='field multicoil image detail noise_gain'.split()
for name,row in limits.items():
    public=next(x for x in contract.splitlines() if x.startswith('| '+name+' |'))
    assert [float(x) for x in public.split('|')[2:-1]]==row
    graded=constants['POOLED_CEILINGS'] if name=='Pooled' else constants['REGIME_CEILINGS'][name]
    assert graded==dict(zip(axes,row))
for i in range(5):
    assert limits['Pooled'][i]<sum(v[i] for k,v in limits.items() if k!='Pooled')/6
print("35 public limits match, all pooled limits independently binding")
def read(name):
    p=a/'r1'/name
    log=p.with_suffix('.log').read_text()
    result=json.loads(p.with_suffix('.json').read_text())
    reward=float(log.split('\n{')[0].splitlines()[-1])
    assert reward==float(name.startswith("oracle"))
    assert (result["counts"]["fail"]==0)==bool(reward)
    return result
def regimes(r):
    return {c['name'].split('_')[2] for c in r['cases'] if c['family']=='regime_sla' and not c['pass'] and 'value' in c['info']}
def margins(r):
    return [100*(1-c['info']['value']/c['info']['ceiling']) for c in r['cases'] if c['family'] in ('pooled_sla','regime_sla')]
if __name__=='__main__':
    for n in ['oracle_dev','oracle_fresh']:
        r=read(n)
        m=margins(r)
        print(n,min(m),max(m),540/r['resource']['elapsed_sec'])
        assert len(m)==35 and min(m)>=15 and max(m)<=24
        assert r['resource']['elapsed_sec']<=135
        again=read(n+'2')
        assert again['resource']['elapsed_sec']<=135
        assert again['pooled']==r['pooled'] and again['regimes']==r['regimes']
        assert [c for c in r['cases'] if c['family']!='resource']==[c for c in again['cases'] if c['family']!='resource']
    for n in ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
        r=read(n)
        print(n,len(regimes(r)),r['counts'])
        if n!='nop':
            assert len(r['pooled'])==5 and len(regimes(r))>=4
        if n in ['r0_winner','strong_competent_baseline']:
            assert r['families']['integrity']['fail']==0
    w=read('white_noise')
    assert w['families']['pooled_sla']['fail']==0
    assert [c['name'] for c in w['cases'] if not c['pass']]==['regime_sla_Coupling_noise_gain']
    print('white_noise fails only Coupling noise gain')
