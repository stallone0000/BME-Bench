from pathlib import Path
import json, datetime
b=Path(__file__).resolve().parent
task=b.parent.name
jobs=Path('synth/b-verify-jobs')
read=lambda f:json.loads(f.read_text())
runs={}
times={}
for name in ['oracle','nop']:
    folder=jobs/(task+'-'+name)
    trial=next(folder.glob('*/verifier')).parent
    result=read(trial/'result.json')
    assert not result.get('exception_info')
    t=result['verifier']
    utc=datetime.datetime.fromisoformat
    times[name]=(utc(t['finished_at'])-utc(t['started_at'])).total_seconds()
    runs[name]=read(trial/'verifier/results.json')
    print(name,trial.name,(trial/'verifier/reward.txt').read_text().strip(),times[name])
for name in ['standalone-bypass','static','strong']:
    runs[name]=read(b/name/'results.json')
    print(name,(b/name/'reward.txt').read_text().strip(),int((b/name/'peak').read_text())/2**20)
for name,r in runs.items():
    print(name,r['counts'],r['seconds'],r['cases'][0])
    print('failure counts', {k:sum(not f['metrics'][k]['pass'] for n,f in r['families'].items() if n!='pooled') for k in 'LRBSW'})
    if r['families']:print([x['value'] for x in r['families']['pooled']['metrics'].values()])
o=runs['oracle']
for k in 'LRBSW':
    for group in ('pooled','worst'):
        n='pooled' if group=='pooled' else max((n for n in o['families'] if n!='pooled'),key=lambda n:o['families'][n]['metrics'][k]['value'])
        m=o['families'][n]['metrics'][k]
        y=runs['strong']['families'][n]['metrics'][k]['value']
        print(f"| {k} | {n} | {m['value']:.10f} | {y:.10f} | {m['limit']} | {100*(1-m['value']/m['limit']):.3f}% |")
print('max errors', [max(c['tolerance_fraction'][k] for c in o['cases'] if 'tolerance_fraction' in c) for k in ('left','right','log10p','mean')])
