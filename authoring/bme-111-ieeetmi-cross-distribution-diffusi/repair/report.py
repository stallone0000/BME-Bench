from pathlib import Path
import json
def read(tag):
    return json.loads(Path('repair',tag+'.json').read_text())['cases']
tags=['oracle1','oracle2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','tv_standard','tv_extended']
a=read(tags[0])
assert [x for x in a if 'peak_bytes' not in x]==[x for x in read('oracle2') if 'peak_bytes' not in x]
assert len(a)==224 and all(x['pass'] for x in a)
print('## Docker verification\n')
print('| Run | Pass | Fail | Reward | Seconds | Peak cgroup bytes | Failed scans | Failed families |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for tag in tags:
    rows=read(tag)
    fail=[x for x in rows if not x['pass']]
    bad=[x for x in fail if 'value' in x and x['family']!='pooled']
    scans={x['name'].split('.')[0] for x in bad}
    fam={x['family'] for x in bad}
    log=dict(x.split() for x in Path(tag+'.log').read_text().splitlines())
    assert bool(fail)==(tag not in tags[:2]) and float(log['reward'])==float(not fail)
    if tag in tags[-3:]: assert len(fam)>=4 and len(set(x['name'].split('.')[1] for x in bad))>=2
    print(f"| {tag} | {len(rows)-len(fail)} | {len(fail)} | {log['reward']} | {int(log['elapsed_ns'])/1e9:.3f} | {log['memory_bytes']} | {len(scans) if len(rows)==224 else 'early exit'} | {len(fam) if len(rows)==224 else 'early exit'} |")
print('\n## Error ceilings\n')
print('| Axis | Scope | Ceiling | Oracle | Headroom | Strong TV | Independent TV | Extended TV |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for key in 'attenuation edge change drift stripe projection'.split():
    for scope in ('pooled','worst scan'):
        def match(x): return x['name']==key if scope=='pooled' else x['name'].endswith('.'+key)
        cap=next(x['limit'] for x in a if match(x))
        vals=[max(x['value'] for x in read(tag) if match(x)) for tag in ['oracle1']+tags[-3:]]
        margin=100*(1-vals[0]/cap)
        assert 15<=margin<=24
        print(f'| {key} | {scope} | {cap} | {vals[0]:.9f} | {margin:.2f}% |',*(f'{v:.9f} |' for v in vals[1:]))
print('\n## Individual failures by acquisition\n')
print('| ID | Family | Strong TV | Independent TV | Extended TV |')
print('|---|---|---|---|---|')
for i in range(12):
    def scan(x): return x['name'].startswith(str(i)+'.')
    family=next(x['family'] for x in a if scan(x))
    print(f'| {i} | {family} |',*[((', '.join(x['name'].split('.')[1] for x in read(tag) if scan(x) and not x['pass']) or 'pass')+' |') for tag in tags[-3:]])
