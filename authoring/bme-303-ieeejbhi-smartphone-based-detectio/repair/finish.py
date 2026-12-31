import subprocess, sys, json
from pathlib import Path
base=Path(__file__).resolve().parent
subprocess.run([sys.executable,base/'audit.py'],check=True)
import report as r
for name in r.names:
    d=r.data[name]
    assert d['elapsed']<=120 and d['elapsed']*4<=600
    assert d['counts']['pass']==86
    assert 'max_dw=0.00e+00, max_dm=0.00e+00' in d['cases'][6]['detail']
    margins=[min(x['headroom_pct'] for x in r.results(name,m)) for m in r.metrics]
    print(name,'binding margins',*[f'{v:.3f}' for v in margins])
for name in ['dev1','unseen1','second1','confirm1']:
    margins=[min(x['headroom_pct'] for x in r.results(name,m)) for m in r.metrics]
    assert all(v >= 15 for v in margins)
    assert sum(15<=v<=24 for v in margins)>=3
for m in r.metrics:
    binding=min(v['headroom_pct'] for n in ['unseen1','second1','confirm1'] for v in r.results(n,m))
    assert 15<=binding<=24
    print(m,'tightest across all validation sets',round(binding,3))
for m in r.metrics:
    for x,y in zip(r.results('dev1',m),r.results('finalOriginal',m)):
        assert x['mean']==y['mean']
strong=r.controls[-1]
assert all(case['passed'] for case in r.data[strong]['cases'][:8])
assert r.nfail(strong)>=4
assert (base/'smoke.log').read_text().count('Interface OK')==2
status=dict(status='ready_for_b',task_id=r.seed['task_id'],subdomain=r.seed['subdomain'],stack=r.seed['stack'],
            gpu_required=False,repo_url=r.seed['repo_url'],commit_sha=r.seed['head_sha'],
            real_system_mechanisms=[
            'Dual-microphone respiratory acquisition with time-varying multipath and lung leakage',
            'Event-preserving contact recovery and zero-phase phone bandwidth alignment',
            'Event-free background moment estimation and source-only pre-patch frequency transfer'],
            wrong_controls_failed=len(r.controls),strong_baseline_failed_regimes=r.nfail(strong))
if '--write' in sys.argv:
    p=r.a/'A-STATUS.json'
    tmp=p.with_suffix('.new')
    tmp.write_text(json.dumps(status,indent=2)+'\n')
    tmp.replace(p)
