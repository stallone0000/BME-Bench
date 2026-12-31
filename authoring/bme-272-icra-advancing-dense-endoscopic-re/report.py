from pathlib import Path
import json
import re
import subprocess
import statistics
from audit import task, here, seed, bounds

runs = here/'runs/repair'
subprocess.run(['sha256sum', '--quiet', '-c', str(here/'frozen.sha256')], cwd=task, check=True)
names = ['dev1','dev2','fresh1','fresh2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','planar']
data = {n:json.loads((runs/f'{n}.json').read_text()) for n in names}
dev = data['dev1']
keys = list(dev['pooled_limits'])
labels = ['Position (mm)', 'Rotation (degrees)', 'Depth (mm)', 'Normal (degrees)', 'RGB']
def summary(record):
    rows = list(record['regime_metrics'].values())
    assert len(rows)==12
    for k in keys:
        assert abs(statistics.mean(x[k] for x in rows) - record['pooled_metrics'][k]) < 1.e-12
    return [record['pooled_metrics'], {k:max(x[k] for x in rows) for k in keys}]

for name in ['dev','fresh']:
    first, other = data[name+'1'], data[name+'2']
    for field in ['regime_metrics','pooled_metrics','families']:
        assert first[field] == other[field]
    for result in [first,other]:
        assert result['reward']==1 and result['counts']['pass']==34
        assert result['elapsed_sec'] < 120
        assert '0.00e+00' in next(c['detail'] for c in result['cases'] if c['family'].startswith('F03'))
bench = [summary(data[n]) for n in ['dev1','fresh1','strong_competent_baseline','planar']]
margins = []
records = []
fails = {}
for n, result in data.items():
    log = (runs/f'{n}.log').read_text()
    peak = int(re.search(r'peak=(\d+)',log)[1])/2**20
    assert peak < 3072
    assert list(result['pooled_limits'].values())==bounds['LIMIT']
    assert list(result['regime_limits'].values())==bounds['WORST']
    assert result['reward'] == float(n in names[:4])
    assert result['counts']['total'] == (24 if n in ('nop','standalone_bypass') else 34)
    if result['pooled_metrics']:
        summary(result)
        misses = [sum(r[k]>result['regime_limits'][k] for k in keys) for r in result['regime_metrics'].values()]
        failed = sum(x>0 for x in misses)
        fails[n] = sum(x>=2 for x in misses)
        bad = ', '.join(label.split()[0] for label,k in zip(labels,keys) if result['pooled_metrics'][k]>result['pooled_limits'][k]) or 'none'
        findings = f'{bad} | {failed}/12 | {fails[n]}/12'
        assert all(c['passed'] for c in result['cases'] if c['family'][:3] in ('F01','F02','F03','F04')), n
    else:
        findings = 'starter rejection | — | —'
    records.append(f"| {n} | {result['reward']:.1f} | {result['counts']['pass']}/{result['counts']['total']} | {result['elapsed_sec']:.3f} | {peak:.1f} | {findings} |")
assert fails['strong_competent_baseline'] >= 4
for j,kind in enumerate(['pooled','worst']):
    for i,k in enumerate(keys):
        limit = bounds[['LIMIT','WORST'][j]][i]
        a,b,c,d = [r[j][k] for r in bench]
        ma,mb = [100*(1-x/limit) for x in (a,b)]
        margins.append(f'| {kind} | {labels[i]} | {limit} | {a:.7f} | {ma:.2f}% | {b:.7f} | {mb:.2f}% | {c:.7f} | {d:.7f} |')
report = (here/'report-template.md').read_text()
for key,value in [('RUNS','\n'.join(records)),('MARGINS','\n'.join(margins)),('SEED',(runs/'fresh.seed').read_text().strip()),('RATIO',f"{600/max(data[n]['elapsed_sec'] for n in names[:4]):.2f}")]:
    report = report.replace('{{'+key+'}}', value)
(here/'A-REPORT.md').write_text(report)
print(*margins, *records, sep='\n')
