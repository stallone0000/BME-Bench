from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parent
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(f):return json.loads(f.read_text())
def harbor(agent):
    path,=(jobs/(task+'-'+agent)).glob('*__*/result.json')
    t=read(path)
    assert t['exception_info'] is None
    v=t['verifier']
    dt=lambda k:datetime.datetime.fromisoformat(v[k])
    print(agent,path.parent.name,dt('finished_at')-dt('started_at'),(path.parent/'verifier/reward.txt').read_text().strip())
    return read(path.parent/'verifier/results.json')
o=harbor('oracle')
n=harbor('nop')
s=read(b/'strong-log/results.json')
for name in ['nop','bypass','static','strong']:
    d=read(b/(name+'-log/results.json'))
    print(name,d['counts'],d['seconds'])
print('nominal',max(c['nominal_ratio'] for c in o['cases'][:-1]))
print('J',min(c['J'][0] for c in o['cases'][:-1]),max(c['J'][1] for c in o['cases'][:-1]))
lines=['| Axis | Gate | Oracle | Strong | Ceiling | Oracle margin |','|---|---|---:|---:|---:|---:|']
for gate,limits in [('Mean',[.01405,.00205,.000955,.00121,.00271,.0072]),('Maximum',[.0256,.00575,.00270,.00378,.00685,.01375])]:
    for axis,bound in zip(o['cases'][-1]['scores'],limits):
        def value(data):
            vals=[c['scores'][axis] for c in data['cases']]
            return vals[-1] if gate=='Mean' else max(vals[:-1])
        lines.append(f'| {axis} | {gate} | {value(o)} | {value(s)} | {bound} | {100*(1-value(o)/bound):.2f}% |')
print('\n'.join(lines))
(b/'metrics.md').write_text('\n'.join(lines)+'\n')
