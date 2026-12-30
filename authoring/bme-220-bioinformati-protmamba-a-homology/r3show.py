import sys,json
from pathlib import Path
for name in sys.argv[1:]:
 p=Path(__file__).parent/'r3'/name/'results.json'
 if not p.exists(): continue
 d=json.loads(p.read_text())
 print(name,d['counts'],d.get('elapsed_sec'))
 keys='switch preview full shared moved handoff max_abs'.split()
 rows=[c['metrics'] for c in d['cases'] if 'max_abs' in c.get('metrics',{}) and 'full' in c['metrics']]
 if not rows: print([c['detail'] for c in d['cases'] if not c["passed"]][:3]); continue
 if len(sys.argv)<4:
  for r in rows: print(*(f'{r[k]:.6g}' for k in keys))
 print('avg',*(f'{sum(r[k] for r in rows)/len(rows):.6g}' for k in keys))
 print('max',*(f'{max(r[k] for r in rows):.6g}' for k in keys))
