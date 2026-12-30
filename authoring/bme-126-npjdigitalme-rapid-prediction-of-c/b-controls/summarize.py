import json
from pathlib import Path
from datetime import datetime
a=Path(__file__).resolve().parents[1]
b=a/'b-controls'
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p): return json.loads(p.read_text())
def results(p,reward):
    assert float((p/'reward.txt').read_text())==reward
    r=read(p/'results.json')
    assert r['counts']['total']==26 and (r['counts']['pass']==26)==bool(reward)
    return r['cases']
for agent,reward in [('oracle',1),('nop',0)]:
    d=jobs/(a.name+'-'+agent)
    stats=read(d/'result.json')['stats']
    assert stats['n_completed_trials']==1 and not stats['n_errored_trials']
    trial,=d.glob('*/result.json')
    r=read(trial)
    assert r['exception_info'] is None and r['verifier_result']['rewards']['reward']==reward
    seconds=(datetime.fromisoformat(r['verifier']['finished_at'])-datetime.fromisoformat(r['verifier']['started_at'])).total_seconds()
    c=results(trial.parent/'verifier',reward)
    if agent=='oracle': oracle=c
    print(agent,trial.parent.name,seconds,c[0])
for kind in ('nop','bypass','static','strong','archived'):
    c=results(b/kind/'logs',0)
    print(kind,sum(x['passed'] for x in c))
    if kind=='strong': strong=c
rev=results(b/'reverse/logs',1)
assert rev[1:-1]==oracle[-2:0:-1]
for mode,limit in [('mean',[1.007,.222,.235,.26,1.85,1.55]),('worst',[2.23,.64,.77,1.07,4.35,4.9])]:
    for k,cap in zip(oracle[-1]['metrics'],limit):
        def val(data):
            return data[-1]['metrics'][k] if mode=='mean' else max(x['metrics'][k] for x in data[1:-1])
        o,s=val(oracle),val(strong)
        assert o<=.85*cap
        print(f'| {mode} | {k} | {o} | {s} | {cap} | {100*(1-o/cap):.2f}% |')
