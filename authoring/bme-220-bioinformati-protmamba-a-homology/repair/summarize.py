from pathlib import Path
import json,sys
for path in sys.argv[1:]:
 p=Path('repair')/path/'results.json'
 if not p.exists(): continue
 r=json.loads(p.read_text())
 rows=[c for c in r['cases'] if c['name'].startswith('F')]
 d=[v['metrics']['moved_count']/v['metrics']['N'] for v in rows if 'N' in v['metrics']]
 if not d:continue
 print(path, r['counts'], r['elapsed_sec'],len(set(c['family'] for c in rows if not c['passed'])),sum('handoff=' in c['detail'] and 'moved=' in c['detail'] for c in rows))
 print('Suite',*[f"{v['mean']:.7f} ({v['headroom_pct']:.2f}%)" for v in r['suite'].values()])
 print('Worst',end=' ')
 for name,cap in zip([*r['suite'],'max_abs'],[.0366,.0369,.039,.01535,.0082,1.30]):
    x=max(c['metrics'][name] for c in rows)
    print(f'{x:.7f} ({100*(1-x/cap):.2f}%)',end=' ')
 print()
