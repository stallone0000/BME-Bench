from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
d=a/'r2-verify'
for p in sorted(d.glob('*/results.json')):
 j=json.loads(p.read_text())
 log=(p.parent.with_suffix('.log')).read_text()
 ms=[c['detail']['metrics'] for c in j['cases'] if 'metrics' in c['detail']]
 errors=[c['family'][:3] for c in j['cases'] if not c['pass']]
 timing=re.findall('elapsed_ns=(.*)',log)
 print(p.parent.name,j['reward'],round(int(timing[0])*1e-9,2) if timing else '-',errors)
 for c in j['cases']:
  if c['family'].startswith('F04'):print('engine',c['detail']['elapsed_sec'])
  if c['family'].startswith('F05'):print(c['detail'])
 if ms:
  print('pool',*[x['value'] for x in ms[-1].values()])
  print('min,max',*[str(min(v))+','+str(max(v)) for k in ms[0] for v in [[m[k]['headroom_pct'] for m in ms]]])
