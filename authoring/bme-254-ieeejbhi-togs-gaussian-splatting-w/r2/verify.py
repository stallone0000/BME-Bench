import json,ast,hashlib,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
a=d.parent
t=a.parents[1]/'tasks'/a.name
subprocess.run(['sha256sum','-c',d/'frozen.sha256'],cwd=t,check=True)
subprocess.run(['sha256sum','-c',d/'controls.sha256'],cwd=a,check=True)
names=['dev','validation','r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
results={n:json.loads((d/f'logs/{n}.json').read_text()) for n in names}
caps=next(ast.literal_eval(x.value) for x in ast.parse((t/'tests/run_verifier.py').read_text()).body if isinstance(x,ast.Assign) and x.targets[0].id=='CEILINGS')
margins=[]
for i,(n,r) in enumerate(results.items()):
    ok=i<2
    assert r['all_passed']==ok and r['counts']['total']==53
    assert 'reward '+str(float(ok))+' peak' in (d/f'logs/{n}.log').read_text()
    print(n,r['counts'],r['timings'])
    if i>=5:
        assert not r['families']['integrity_and_anti_bypass']['passed']
        continue
    assert all(r['families'][k]['passed'] for k in ['integrity_and_anti_bypass','blank_probe_and_determinism'])
    assert len(r['metrics'])==5
    early='studies_before_irrevocable_failure' in r['timings']
    if early:
        assert not ok and any(all(r['metrics'][k][m]['value']>caps[k][m] for k in caps) for m in next(iter(caps.values())))
    for k,metrics in caps.items():
        assert r['families'][k]['passed']==ok
        for m,lim in metrics.items():
            v=r['metrics'][k][m]
            assert v['ceiling']==lim and v['lower_bound_only']==early
            if ok:
                h=100*(1-v['value']/lim)
                margins.append(h)
                assert 15<=h<=24,(k,m,h)
    if ok: assert r['timings']['total_wall_sec']*4<=585
print('min/max margin',min(margins),max(margins))
