from pathlib import Path
import json,datetime
p=Path(__file__).resolve().parent
a=p.parent
task=a.name
jobs=Path('synth/b-verify-jobs')
def read(f):
    return json.loads(f.read_text())
runs={}
timing={}
def collect(name,folder):
    runs[name]=read(folder/'results.json')
    assert float((folder/'reward.txt').read_text())==float(name=='oracle')
for name in ['oracle','nop']:
    job=jobs/(task+'-'+name)
    trial=next(job.glob('*/result.json'))
    info=read(trial)
    assert info['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    assert info['verifier_result']['rewards']['reward']==float(name=='oracle')
    times=info['verifier']
    t=lambda k:datetime.datetime.fromisoformat(times[k].replace('Z','+00:00'))
    timing[name]=(t('finished_at')-t('started_at')).total_seconds()
    collect(name,trial.parent/'verifier')
for name in ['bypass','static','strong','malformed']:
    collect(name,p/name/'verifier')
assert timing['oracle']<=150
print('## Native Harbor and controls\n')
print('Harbor 0.28.0 used Docker with the shared main container. Both native trials had zero exceptions. The times below come from the trial verifier timestamps. Memory is sampled aggregate RSS for the unprivileged processes, including compilation.\n')
print('| Run | Passed | Failed | Failed specimen families | Reward | Verify seconds | Peak MiB |')
print('|---|---:|---:|---:|---:|---:|---:|')
for name,result in runs.items():
    n=result['counts']
    f=sum(v['fail']>0 for k,v in result['families'].items() if k!='mean')
    print(f"| {name} | {n['pass']} | {n['fail']} | {f} | {float(name=='oracle')} | {timing.get(name,'—')} | {result['peak_sample_kib']/1024:.2f} |")
print(f"\nThe 600 s harness provides {600/timing['oracle']:.2f}× the measured oracle time. The internal limit is 565 s.\n")
print('## Normalized errors\n')
print('Headroom equals 100 × (1 − oracle / ceiling). Values are rounded only for display. Maximum refers to the largest of the twelve individual scores.\n')
print('| Axis | Statistic | Oracle | Strong | Ceiling | Headroom |')
print('|---|---|---:|---:|---:|---:|')
for axis,mean,cap in zip('geometry flux porosity pressure radial hoop'.split(),[.45,.389,.392,1.01,1.26,1.23],[.627,.592,.598,1.24,1.28,1.51]):
    for label,limit in [('mean',mean),('maximum',cap)]:
        def val(name):
            rows=runs[name]['cases']
            if label=='mean':
                return next(r['value'] for r in rows[12:] if r['axis']==axis)
            return max(r['scores'][axis] for r in rows[:12])
        x,y=val('oracle'),val('strong')
        assert x<=.85*limit
        print(f'| {axis} | {label} | {x:.10g} | {y:.10g} | {limit} | {100*(1-x/limit):.2f}% |')
print('\n## Strong control by specimen\n')
print('| Index | Family | Geometry | Flux | Porosity | Pressure | Radial | Hoop |')
print('|---:|---|---:|---:|---:|---:|---:|---:|')
for r in runs['strong']['cases'][:12]:
    print('|',r['specimen'],'|',r['family'],'|',' | '.join(f'{v:.8g}' for v in r['scores'].values()),'|')
