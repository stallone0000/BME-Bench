import json,datetime
from pathlib import Path
base=Path(__file__).resolve().parent
a=base.parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):return json.loads(p.read_text())
runs={}
for name in ['oracle','nop']:
    folder=jobs/(a.name+'-'+name)
    trial=next(folder.glob('*/result.json'))
    j=read(trial)
    assert not j['exception_info'] and read(folder/'result.json')['stats']['n_errored_trials']==0
    start,end=[datetime.datetime.fromisoformat(j['verifier'][key].replace('Z','+00:00')) for key in ('started_at','finished_at')]
    dt=(end-start).total_seconds()
    d=trial.parent/'verifier'
    runs[name]=read(d/'results.json')
    r=runs[name]
    assert float((d/'reward.txt').read_text())==j['verifier_result']['rewards']['reward']
    print('|',name,'|',j['verifier_result']['rewards']['reward'],'|',dt,'|',r['seconds'],'|',r['peak_kib'],'| 0 |')
    for file in ('results.json','reward.txt'):
        (base/(name+'-'+file)).write_bytes((d/file).read_bytes())
print()
for name in ['bypass','static','competent','prior-winning','strong','old-oracle','repeat','line','preferred']:
    f=base/name/'logs/verifier/results.json'
    if f.exists() and read(f)['counts']['total']==91:runs[name]=read(f)
for name,r in runs.items():
    c=r['counts']
    failed={x['family'] for x in r['cases'] if not x['passed']}
    print('|',name,'|',float(not c['fail']),'|',c['pass'],'|',c['fail'],'|',len(failed-{'pooled'}),'|')
if 'repeat' in runs: assert runs['repeat']['cases']==runs['oracle']['cases']
print()
for k in ('pooled','regimes'):
    for j in range(7):
        def worst(name):
            group=runs[name]['cases'][j::7]
            return group[-1] if k=='pooled' else max(group[:-1],key=lambda c:c['value'])
        w=worst('oracle')
        print('|',k,'|',w['metric'],'|',w['limit'],'|',w['value'],'|',w['family'],'|',round(100*(1-w['value']/w['limit']),3),'% |',' | '.join(str(worst(name)['value']) for name in ['preferred','line','strong','competent','prior-winning','old-oracle'] if name in runs),'|')
