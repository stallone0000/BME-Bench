import sys,json
from pathlib import Path
for name in sys.argv[1:]:
 p=Path(__file__).parent/'r1'/name/'results.json'
 if not p.exists(): continue
 d=json.loads(p.read_text())
 print(name,d['counts'],d.get('resources'))
 s=d.get('suite_metrics',{})
 if not s.get('means'):
  print(d['cases'][-1]); continue
 keys=['switch','preview','full','shared','moved','handoff','max_abs_E']
 for family,r in s['per_family'].items():
  print(family[:3],r['N'],r['density'],*(f'{r[k]:.6f}' for k in keys))
 print('avg',*(f'{v:.6f}' for v in s['means'].values()))
 print('max',*(f'{max(r[k] for r in s["per_family"].values()):.6f}' for k in keys))
