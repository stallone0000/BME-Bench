"""Check the two Harbor receipts and compare against offline Docker replays."""
import json
from pathlib import Path
from datetime import datetime

controls = Path(__file__).resolve().parent
task = controls.parent.name
jobs = controls.parents[2]/'synth'/'b-verify-jobs'
def read(p):
    return json.loads(p.read_text())

def replay(name):
    log = (controls/(name+'.log')).read_text()
    output, data = log.split('\n{\n',1)
    assert output.splitlines()[-1] == ('1.0' if name=='oracle' else '0.0')
    return json.loads('{\n'+data)

for agent,reward in [('oracle',1.0),('nop',0.0)]:
    job = jobs/(task+'-'+agent)
    assert read(job/'lock.json')['harbor']['version']=='0.28.0'
    stats = read(job/'result.json')['stats']
    assert stats['n_completed_trials']==1 and stats['n_errored_trials']==0
    trial, = job.glob('*/result.json')
    record = read(trial)
    assert record['agent_info']['name']==agent and record['exception_info'] is None
    assert record['reward_valid'] and record['verifier_result']['rewards']['reward']==reward
    folder = trial.parent/'verifier'
    assert (folder/'reward.txt').read_text().strip()==str(reward)
    result = read(folder/'results.json')
    assert result['complete'] and len(result['families'])==6
    assert all(v['total']==2 and v['pass']==2*reward for v in result['families'].values())
    cases = result['cases']
    assert [r['id'] for r in cases]==list(range(12))
    assert cases==replay(agent)['cases']
    assert all(r['pass']==bool(reward) and 'incomplete' not in r['errors'] for r in cases)
    stamp = lambda k: datetime.fromisoformat(record['verifier'][k].replace('Z','+00:00'))
    duration = (stamp('finished_at')-stamp('started_at')).total_seconds()
    print(agent,trial.parent.name,duration,result['peak_rss_bytes'],result['counts'])
    assert duration*4<=600 and result['peak_rss_bytes']<=3*1024**3
    if agent=='nop':
        assert 'discrepancy' not in result['metrics']
        for r in cases:
            assert {'fluence','floor','coverage','zero_dose'} <= set(r['errors'])
            assert len(r['metrics'])==5 and 'discrepancy' not in r['metrics']
            assert r['metrics']['target']==1 and r['metrics']['burden']==0
    else:
        assert cases==read(controls/'pre-repair-oracle.json')['cases']
        limits = [(0.0367,0.0385),(0.0108,0.0122),(0.00351,0.00405),
                  (0.000543,0.000622),(0.0466,0.065),(0.402,0.438)]
        assert len(result['metrics'])==len(limits)
        for (k,values),bounds in zip(result['metrics'].items(),limits):
            for i,(v,b) in enumerate(zip(values,bounds)):
                assert v<=.85*b
                print(k,i,b,v,replay('strong')['metrics'][k][i],replay('refit')['metrics'][k][i],round(100*(1-v/b),2))
for name in ['standalone-bypass','static','strong','refit','nan','malformed','crash']:
    r = replay(name)
    assert r['counts']['fail']==12
    assert bool(r.get('complete')) == (name in ['static','strong','refit'])
    if name=='strong':
        assert all('sensitivity' in row['errors'] for row in r['cases'])
    print(name,r['counts'],r.get('failure','complete'))
