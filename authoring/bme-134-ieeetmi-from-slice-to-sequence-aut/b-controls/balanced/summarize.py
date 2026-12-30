import json,datetime
from pathlib import Path
base=Path(__file__).resolve().parent
a=base.parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
runs={}
def load(f):return json.loads(f.read_text())
print('| Native Harbor 0.28.0 | Reward | Verification s | Inference s | Worker peak KiB | Exceptions |')
print('|---|---:|---:|---:|---:|---:|')
for name in ['oracle','nop']:
    job=jobs/(a.name+'-'+name)
    path=next(job.glob('*/result.json'))
    trial=load(path)
    assert trial['exception_info'] is None and load(job/'result.json')['stats']['n_errored_trials']==0
    start,end=[datetime.datetime.fromisoformat(trial['verifier'][key].replace('Z','+00:00')) for key in ('started_at','finished_at')]
    dt=(end-start).total_seconds()
    d=path.parent/'verifier'
    for f in ['test-stdout.txt','reward.txt','results.json']:
        (base/(name+'-'+f)).write_bytes((d/f).read_bytes())
    runs[name]=run=load(d/'results.json')
    reward=float((d/'reward.txt').read_text())
    assert reward==trial['verifier_result']['rewards']['reward']
    print('|',name,'|',reward,'|',dt,'|',run['inference_sec'],'|',(d/'test-stdout.txt').read_text().splitlines()[0].split()[-1],'| 0 |')
print('\n| Candidate | Reward | Pass | Fail | Failing regimes excluding pool |')
print('|---|---:|---:|---:|---:|')
for name in ['bypass','static','preferred','strong']:
    runs[name]=load(base/name/'logs/verifier/results.json')
for name,r in runs.items():
    p=r['counts']
    print('|',name,'|',float(not p['fail']),'|',p['pass'],'|',p['fail'],'|',len(set(c['family'] for c in r['cases'] if not c['pass'])-{'pooled','runtime'}) if p['total']==104 else 'blocked','|')
print('\n## Complete loss comparison\n')
print('Margins equal 100 × (1 − oracle / ceiling). Counts have integer outcomes. Each regional count limit is 2.4 and each pooled count limit is 28.8. Negative margins indicate failures.\n')
print('| Regime | Metric | Ceiling | Oracle | Margin % | Strong | Preferred |')
print('|---|---|---:|---:|---:|---:|---:|')
for i in list(range(96,104))+list(range(96)):
    x,y,z=[runs[key]['cases'][i] for key in ['oracle','strong','preferred']]
    print('|',x['family'],'|',x['name'],'|',round(x['limit'],8),'|',x['value'],'|',round(100*(1-x['value']/x['limit']),3),'|',y['value'],'|',z['value'],'|')
