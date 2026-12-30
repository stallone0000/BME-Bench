from pathlib import Path
from datetime import datetime
import json
here=Path(__file__).resolve().parent
a=here.parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
read=lambda f:json.loads(f.read_text())
runs={}
timing={}
for key in ['oracle','nop']:
    job=jobs/(a.name+'-'+key)
    trial=next(job.glob('*/result.json'))
    r=read(trial)
    timing[key]=(datetime.fromisoformat(r['verifier']['finished_at'])-datetime.fromisoformat(r['verifier']['started_at'])).total_seconds()
    v=trial.parent/'verifier'
    reward=float((v/'reward.txt').read_text())
    assert r['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    assert r['verifier_result']['rewards']['reward']==reward
    runs[key]=read(v/'results.json')
    (here/(key+'.json')).write_text((v/'results.json').read_text())
    print(key,trial.parent.name,reward,timing[key],600/timing[key])
for key in ['bypass','static','strong','prior','malformed','latent','uncorrected','perfect_strong']:
    runs[key]=read(here/key/'results.json')
lines=[]
def add(s):
    lines.append(s)
add('| Run | Reward | Passed | Failed | Complete histories | SLA passes / 30 | Peak RSS KiB |')
add('|---|---:|---:|---:|---:|---:|---:|')
for name,r in runs.items():
    c=r['counts']
    assert c['total']==22
    add(f"| {name} | {float(c['fail']==0)} | {c['pass']} | {c['fail']} | {sum('scores' in x for x in r['cases'])} | {sum(x['passed'] for x in r['families'].values())} | {r['peak_kib']} |")
add('')
add('## All inclusive upper bounds')
add('')
add('Margin is 100 × (1 − oracle / ceiling). Negative values indicate failures. The last two columns run each transfer with exact latent inputs.')
add('')
add('| Statistic | Oracle | Strong | Ceiling | Margin | Exact oracle input | Exact strong input |')
add('|---|---:|---:|---:|---:|---:|---:|')
for key,f in runs['oracle']['families'].items():
    o,s,x,p=[runs[z]['families'][key]['value'] for z in ['oracle','strong','latent','perfect_strong']]
    v=f['limit']
    add(f'| {key} | {o} | {s} | {v} | {100*(1-o/v):.3f}% | {x} | {p} |')
add('')
add('## Specimen diagnostics')
add('')
add('Each row gives the six oracle scores in contract order. The final column lists exceeded regime maxima. Index i uses seed 811391 + i.')
add('')
add('| i | Geometry | Flux | Uptake | Pressure | Radial | Hoop | Over limit |')
add('|---|---:|---:|---:|---:|---:|---:|---|')
for r in runs['oracle']['cases'][:16]:
    keys=['geometry','flux','uptake','pressure','radial','hoop']
    fails=[k for k,x in zip(keys,r['scores']) if x>runs['oracle']['families'][r['family']+'/'+k]['limit']]
    add('| '+ ' | '.join([r['name'],*map(str,r['scores']),', '.join(fails) or 'none'])+' |')
(here/'tables.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:10]))
