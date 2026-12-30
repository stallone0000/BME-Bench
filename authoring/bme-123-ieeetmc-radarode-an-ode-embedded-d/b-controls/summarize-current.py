from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
runs={}
def read(p):
    return json.loads(p.read_text())
for mode in ['oracle','nop']:
    job=jobs/(a.name+'-'+mode)
    t=next(job.glob('*/result.json'))
    data=read(t)
    assert data['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    duration=(datetime.fromisoformat(data['verifier']['finished_at'])-datetime.fromisoformat(data['verifier']['started_at'])).total_seconds()
    runs[mode]=(t.parent/'verifier',duration)
for mode in ['standalone-bypass','static','strong','r0','logscale']:
    runs[mode]=(b/mode,read(b/mode/'results.json')['seconds'])
metrics={}
for mode,(folder,duration) in runs.items():
    r=read(folder/'results.json')
    reward=(folder/'reward.txt').read_text().strip()
    assert r['counts']['total']==239
    metrics[mode]={(c['family'],c['name']):c for c in r['cases'] if 'limit' in c}
    print('|',mode,'|',reward,'|',duration,'|',r['counts']['pass'],'|',r['counts']['fail'],'|',r['families']['session']['pass'],'|',sum(c['pass'] for c in metrics[mode].values()),'|',max(c.get('rss_kib',0) for c in r['cases']),'|')
print()
print('| Group | Axis | Ceiling | Oracle | Headroom % | Strong | Round 0 | Paired oracle |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for k,c in metrics['oracle'].items():
    print('',*k,c['limit'],c['value'],round(100*(1-c['value']/c['limit']),4),*(metrics[m][k]['value'] for m in ['strong','r0','logscale']),'',sep=' | ')
for mode in ['oracle','logscale','strong','r0']:
    vals=[(100*(1-c['value']/c['limit']),k) for k,c in metrics[mode].items()]
    print(mode,min(vals),max(vals),sum(v<15 for v,k in vals),sum(v<0 for v,k in vals))
