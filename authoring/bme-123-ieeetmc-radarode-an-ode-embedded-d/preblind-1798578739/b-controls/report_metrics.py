from pathlib import Path
import json
b=Path(__file__).resolve().parent
jobs=b.parents[2]/'synth/b-verify-jobs'
def read(name):
    d=b/name
    if name in ['oracle','nop']:
        d=next((jobs/(b.parent.name+'-'+name)).glob('*/verifier'))
    return json.loads((d/'results.json').read_text())
names=['oracle','unclipped','strong','archived','static','standalone-bypass','nop']
data={n:read(n) for n in names}
def guards(n):
    return [c for c in data[n]['cases'] if 'guards' in c]
print('| Submission | Passed | Failed | Record gates passed | Complete regimes passed | Reward |')
print('|---|---:|---:|---:|---:|---:|')
for n,d in data.items():
    g=guards(n)
    r=sum(v for f,v in d['families'].items() if f not in ('source','execution','pooled'))
    print('|',n,'|',d['counts']['pass'],'|',d['counts']['fail'],'|',sum(c['pass'] for c in g),'/',len(g),'|',r,'|',float(d['counts']['pass']==174),'|')
print('\nEarly exceptions terminate evaluation after the source and execution checks. Each complete run has 1 source, 108 record, 60 regime and 5 pooled checks.\n')
print('| Regime | Axis | Oracle | Unclipped | Strong | Archived | Ceiling | Oracle margin |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for x,u,y,z in zip(*(data[n]['cases'] for n in names[:4])):
    if 'value' not in x:continue
    print('|',x['family'],'|',x['name'],'|',x['value'],'|',u['value'],'|',y['value'],'|',z['value'],'|',x['limit'],'|',f"{100*(1-x['value']/x['limit']):.2f}% |")
print('\n| Submission | Max R error (ms) | Min interval (ms) | Min ratio | Max ratio | Peak worker KiB |')
print('|---|---:|---:|---:|---:|---:|')
for n in names[:5]:
    g=guards(n)
    print('|',n,'|',' | '.join(str(fn(c['guards'][i] for c in g)) for i,fn in enumerate([max,min,min,max])),'|',max(c['rss_kib'] for c in g),'|')
print('| Limits | 16 | 450 | 0.84 | 1.16 | 3145728 |')
for c in guards('oracle'):
    if not c['pass']:print('\nFailed oracle gate',c)
