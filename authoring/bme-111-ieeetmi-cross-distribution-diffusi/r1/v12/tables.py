import json
from pathlib import Path
from statistics import mean
import check
root=Path(__file__).resolve().parent
def load(label):
    path=root/label
    r=json.loads((path/'results.json').read_text())
    log=dict(line.split() for line in (path/'run.log').read_text().splitlines())
    scans=[c for c in r['cases'] if 'metrics' in c]
    errors=[c for c in r['cases'] if 'limit' in c and not c['pass']]
    gates=[c for c in r['cases'] if 'limit' in c]
    scores={key:[row['metrics'][key] for row in scans] for key in scans[0]['metrics']}
    peak=next(c for c in r['cases'] if c['name']=='worker')['peak_bytes']
    return dict(scores=scores,gates=gates,errors=errors,peak=peak,probe=max(max(c['operators']) for c in scans),elapsed=int(log['elapsed_ns'])*1e-9,passed=r['counts']['pass'],reward=log['reward'])
labels=['oracle_dev','oracle_dev_repeat','oracle_fresh','oracle_fresh_repeat','second','third','fourth','timing_dev','timing_fresh','timing_second','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','lsqr_adapter']
data={name:load(name) for name in labels}
print('| Run | Reward | Pass / 38 | Regimes over limit | Pooled failures | Maximum probe error | Seconds |')
print('|---|---:|---:|---:|---:|---:|---:|')
for name,x in data.items():
    regimes = len({g['family'] for g in x['errors']}-{'pooled'})
    pooled=sum(g['family']=='pooled' for g in x['errors'])
    print(f"| {name} | {x['reward']} | {x['passed']} | {regimes} | {pooled} | {x['probe']:.3g} | {x['elapsed']:.2f} |")
print()
worst=max(data[label]['elapsed'] for label in labels if label.startswith('timing_'))
rss=max(data[label]['peak'] for label in labels[:10])
print(f"Slowest sequential end-to-end oracle verification took {worst:.3f} s including Python startup, giving {585/worst:.2f}× against the inner cutoff and {600/worst:.2f}× against the task budget. The largest sampled sum of RSS for the oracle trials was {rss:,} bytes.")
print()
strong=data['strong_competent_baseline']
for fam in sorted({c['family'] for c in strong['errors']}):
    print(f"* {fam} failed "+', '.join(c['name'] for c in strong['errors'] if c['family']==fam)+'.')
print()
print('## Error budgets\n')
print('Each maximum is the largest of four regime maxima, hence the largest of twelve examination errors. Headroom is 100 × (1 − error / ceiling) on each binding maximum and pooled statistic.\n')
validation=['oracle_fresh','second','third','fourth']
print('For each statistic the binding validation error is the maximum across the four held-out suites. Every suite is graded separately against the same contract. The second table includes the full range, including nonbinding values above 24%.\n')
print('| Axis | Scope | Limit | Dev | Margin | Worst held-out | Margin | Strong | R0 |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
table=[]
for key in strong['scores']:
    for scope,fn in [('pooled',mean),('max',max)]:
        limit=next(c['limit'] for c in strong['gates'] if c['name']==key and (c['family']=='pooled')==(scope=='pooled'))
        v,s,w=[fn(data[name]['scores'][key]) for name in ['oracle_dev','strong_competent_baseline','r0_winner']]
        vals=[fn(data[name]['scores'][key]) for name in validation]
        h=max(vals)
        print(f'| {key} | {scope} | {limit} | {v:.8g} | {1-v/limit:.2%} | {h:.8g} | {1-h/limit:.2%} | {s:.8g} | {w:.7g} |')
        table.append([key,scope]+[f'{1-z/limit:.2%}' for z in vals])
print('\n| Margin | Scope | A | B | C | D |')
print('|---|---|---:|---:|---:|---:|')
for row in table:
    print('| '+' | '.join(row)+' |')
