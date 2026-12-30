from pathlib import Path
import json,datetime,shutil
root=Path(__file__).resolve().parent
task=root.parents[1].name
def read(f):
    return json.loads(f.read_text())

def native(agent,reward):
    job=Path('synth/b-verify-jobs')/(task+'-'+agent)
    trial,=job.glob('*/result.json')
    data=read(trial)
    assert data['exception_info'] is None and data['reward_valid']
    assert data['verifier_result']['rewards']['reward']==reward
    stamp=data['verifier']
    elapsed=(datetime.datetime.fromisoformat(stamp['finished_at'])-datetime.datetime.fromisoformat(stamp['started_at'])).total_seconds()
    log=trial.parent/'verifier'
    assert float((log/'reward.txt').read_text())==reward
    shutil.copyfile(log/'results.json',root/(agent+'.json'))
    shutil.copyfile(trial,root/(agent+'-trial.json'))
    print(agent,trial.parent.name,elapsed,600/elapsed)
    return elapsed

def evaluate(name):
    d=read(root/(name+'.json'))
    print(name,d['counts'],d.get('worker_sec'),d['peak_bytes'],d.get('error'))
    if 'worst' not in d:
        return d
    passed=0
    values=[c['errors'] for c in d['cases']]
    for level,size in enumerate([120,12,6]):
        averages=[[sum(v[k] for v in values[n:n+size])/size for k in range(6)] for n in range(0,120,size)]
        for k,limit in enumerate(d['limits'][level]):
            assert abs(max(q[k] for q in averages)-d['worst'][level][k])<1e-12
            passed+=sum(q[k]<=limit for q in averages)
        if level==1:
            print('regimes',[[d['metrics'][k] for k in range(6) if q[k]>d['limits'][1][k]] for q in averages])
    print('passed SLAs',passed)
    return d
if __name__=='__main__':
    elapsed=native('oracle',1)
    native('nop',0)
    oracle=evaluate('oracle')
    assert evaluate('repeat')['cases']==oracle['cases']
    for name in ['nop','bypass','static','strong','round3','carrier','mutate','nan','support']:
        d=evaluate(name)
        assert d['counts']['pass']==0
    strong=read(root/'strong.json')
    old=read(root/'round3.json')
    for i,level in enumerate(['Pooled','Regime','Patient']):
        for j,metric in enumerate(oracle['metrics']):
            limit=oracle['limits'][i][j]
            v,s,o=(z['worst'][i][j] for z in [oracle,strong,old])
            assert v<=.85*limit
            print(f'| {level} | {metric} | {limit} | {v:.9f} | {(1-v/limit)*100:.2f}% | {s:.9f} | {o:.9f} |')
