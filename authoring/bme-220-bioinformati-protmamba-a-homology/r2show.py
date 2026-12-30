import sys,json
from pathlib import Path
for name in sys.argv[1:]:
 p=Path(__file__).parent/'r2'/name/'results.json'
 if not p.exists(): continue
 d=json.loads(p.read_text())
 print(name,d['counts'],d.get('elapsed_sec'))
 keys='switch preview full shared moved handoff excursion'.split()
 rows=[c['metrics'] for c in d['cases'] if 'excursion' in c.get('metrics',{}) and 'full' in c['metrics']]
 if not rows: print([c['detail'] for c in d['cases'] if not c['pass']][:3]); continue
 if len(sys.argv)<4:
  for r in rows: print(*(f'{r[k]:.7f}' for k in keys))
 print('avg',*(f'{sum(r[k] for r in rows)/len(rows):.7f}' for k in keys))
 print('max',*(f'{max(r[k] for r in rows):.7f}' for k in keys))
