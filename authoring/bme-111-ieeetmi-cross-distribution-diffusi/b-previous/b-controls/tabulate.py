import json
from pathlib import Path
tags=['oracle','nop','standalone-bypass','static','strong-competent-baseline','converged']
data={t:json.loads(Path('b-controls',t+'.json').read_text()) for t in tags}
print('| Control | Pass | Fail | Reward | Families with failures |')
print('|---|---:|---:|---:|---|')
for t in tags[1:]:
 r=data[t]
 print('|',t,'|',r['counts']['pass'],'|',r['counts']['fail'],'|',float(not r['counts']['fail']),'|',', '.join(k for k,v in r['families'].items() if v['fail']) or 'None','|')
print("""
The original strong control missed only scan 0 stripe RMSE at 0.17326611156 against 0.109. The oracle obtained 0.02086514643 there. This fails the two-regime discrimination requirement. Neither solution was used to choose the scans.

## Quantitative margins

Headroom is 100 × (limit − oracle) / limit. Individual rows show the maximum over 12 acquisitions for each solver. The last column gives the extended iteration run.

| Metric | Scope | Limit | Oracle | Headroom | Strong TV | Extended TV |
|---|---|---:|---:|---:|---:|---:|""")
for k in ['attenuation','edge','change','drift','stripe','projection']:
 for scope in ['pooled','individual']:
  vals=[]
  for tag in ['oracle','strong-competent-baseline','converged']:
   cases=[x for x in data[tag]['cases'] if (x['name']==k if scope=='pooled' else x['name'].endswith('.'+k))]
   vals.append(max(x['value'] for x in cases))
   cap=cases[0]['limit']
  a,b,c=vals
  print(f'| {k} | {scope} | {cap} | {a:.10f} | {100*(1-a/cap):.2f}% | {b:.10f} | {c:.10f} |')
