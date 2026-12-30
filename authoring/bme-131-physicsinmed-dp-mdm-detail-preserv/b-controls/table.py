from pathlib import Path
from datetime import datetime as dt
import json
b=Path(__file__).resolve().parent
task=b.parent.name
def read(p): return json.loads(p.read_text())
runs={}
print('| Run | Reward | Passed | Failed | Seconds | Harbor exceptions |')
print('|---|---:|---:|---:|---:|---:|')
for agent in ['oracle','nop']:
    root=next(Path('synth/b-verify-jobs',task+'-'+agent).glob('*/result.json'))
    trial=read(root)
    elapsed=(dt.fromisoformat(trial['verifier']['finished_at'])-dt.fromisoformat(trial['verifier']['started_at'])).total_seconds()
    log=root.parent/'verifier'
    reward=float((log/'reward.txt').read_text())
    assert trial['verifier_result']['rewards']['reward']==reward
    result=read(log/'results.json')
    counts=result['counts']
    print(f"| Harbor {agent} | {reward} | {counts['pass']} | {counts['fail']} | {elapsed} | {int(trial['exception_info'] is not None)} |")
    runs[agent]=result
    (b/('current-'+agent+'.json')).write_bytes((log/'results.json').read_bytes())
for mode in ['nop','standalone-bypass','naive','strong-competent-baseline','adaptive','archived']:
    result=read(b/(mode+'.json'))
    counts=result['counts']
    print(f"| {mode} | {float(counts['pass']==20)} | {counts['pass']} | {counts['fail']} | {result['seconds']:.3f} | — |")
    runs[mode]=result
print()
print('| Axis | Ceiling | Oracle | Reserve | Strong | Adaptive | Archived oracle |')
print('|---|---:|---:|---:|---:|---:|---:|')
def scans(k): return [case for case in runs[k]['cases'] if case['family'] not in ('aggregate','repeat')]
keys=['oracle','strong-competent-baseline','adaptive','archived']
for agg,limits in [('mean',[.00385,.0164,.0156,.0048,.000435,.0122]),('max',[.00531,.0237,.0214,.00672,.000755,.0221,1.12])]:
    for name,cap in zip('Magnitude Detail Unseen Calibration Air Inlier Peak'.split(),limits):
        vals=[runs[k]['cases'][-1]['metrics'][name] if agg=='mean' else max(c['metrics'][name] for c in scans(k)) for k in keys]
        print(f'| {name} {agg} | {cap} | {vals[0]:.12f} | {100*(1-vals[0]/cap):.3f}% | '+ ' | '.join(f'{x:.12f}' for x in vals[1:])+' |')
print()
print('| Scan | Oracle failures | Strong failures | Adaptive failures | Archived oracle failures |')
print('|---|---|---|---|---|')
for row in zip(*(scans(k) for k in keys)):
    print('| '+row[0]['id']+' | '+' | '.join(', '.join(c['failures']) or 'pass' for c in row)+' |')
print()
for k in keys:
    print(k, max(c['peak_KiB'] for c in scans(k)), 'KiB  ')
