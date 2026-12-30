import json
from pathlib import Path
def read(name):
    return json.loads(Path(name).read_text())
def result(role):
    return read(role+'/log/results.json')
limits=dict(Kernel=(.0247,.0288),Fields=(.00264,.00336),Sensitivity=(.00077,.00115),
            Delivery=(.00101,.00137),Target=(.0168,.0181),Burden=(.540,.548))
def value(d,k,j):
    if j: return max(c['metrics'][k] for c in d['cases'])
    return d['pooled'][k]
oracle=read('oracle.json')
strong=result('strong')
old=result('archived')
print('| Measurement | Statistic | Ceiling | Oracle | Unused | Strong | Round 1 |')
print('|---|---|---:|---:|---:|---:|---:|')
for k,lim in limits.items():
    for j,cut in enumerate(lim):
        o,s,w=[value(d,k,j) for d in (oracle,strong,old)]
        print('|',k,'|',['Mean','Max'][j],f'| {cut} | {o} | {100*(1-o/cut):.4f}% | {s} | {w} |')
print()
for name in ['probe','probe2','probe3']:
    if not Path(name+'/log/results.json').exists(): continue
    d=result(name)
    print(name,d['counts'],set(e for c in d['cases'] for e in c['errors']))
    for k,lim in limits.items():
        print(k,[(value(d,k,j),100*(1-value(d,k,j)/cut)) for j,cut in enumerate(lim)])
