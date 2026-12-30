from pathlib import Path
import json
from datetime import datetime as dt
here=Path(__file__).resolve().parent
task=here.parents[1].name
data={}
def load(path):
    return json.loads(path.read_text())
print('## Execution matrix\n')
print('| Run | Reward | Passed | Failed | Failed regimes | Verifier seconds | Harbor errors |')
print('|---|---:|---:|---:|---:|---:|---:|')
for name in 'oracle nop strong unclipped static standalone-bypass nan dtype bounds shape crash tamper'.split():
    sec=err='—'
    if name in ('oracle','nop'):
        job=Path('synth/b-verify-jobs')/(task+'-'+name)
        root=next(job.glob('*/verifier'))
        trial=load(root.parent/'result.json')
        times=trial['verifier']
        sec=(dt.fromisoformat(times['finished_at'])-dt.fromisoformat(times['started_at'])).total_seconds()
        err=load(job/'result.json')['stats']['n_errored_trials']
    else:
        root=here/name
    obj=load(root/'results.json')
    reward=(root/'reward.txt').read_text().strip()
    data[name]={c['name']:c for c in obj['cases']}
    counts=obj['counts']
    fail=sum(not ok for f,ok in obj['families'].items() if f not in ('execution','sources','pooled')) if counts['total']==174 else '—'
    print('',name,reward,counts['pass'],counts['fail'],fail,sec,err,'',sep=' | ')
print('\nCounts include source integrity, 108 record gates, 60 regime limits and five pooled limits. An invalid submission stops at its first fatal error. Dashes indicate checks that did not run or measurements outside Harbor.\n')
print('## Measurements\n')
print('Timing is in ms and voltages are in mV. Margin equals 100 × (1 − oracle / ceiling). Values below use round-trip precision.\n')
print('| Regime and metric | Oracle | Strong | Previous winner | Ceiling | Oracle margin (%) |')
print('|---|---:|---:|---:|---:|---:|')
for key,c in data['oracle'].items():
    if 'limit' in c:
        print(f"| {key} | {c['value']} | {data['strong'][key]['value']} | {data['unclipped'][key]['value']} | {c['limit']} | {100*(1-c['value']/c['limit']):.3f} |")
print('\n## Corruption checks\n')
print('| Run | Records passing | Largest absolute R error (ms) | Smallest gap (ms) | Minimum ratio | Maximum ratio |')
print('|---|---:|---:|---:|---:|---:|')
for name in ['oracle','strong','unclipped','static']:
    rows=[c for c in data[name].values() if 'ratio' in c]
    print(f"| {name} | {sum(c['pass'] for c in rows)} | {max(c['max_r'] for c in rows)} | {min(c['min_gap'] for c in rows)} | {min(c['ratio'][0] for c in rows)} | {max(c['ratio'][1] for c in rows)} |")
