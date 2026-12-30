import json,sys
from pathlib import Path
for name in sys.argv[1:]:
 r=Path('runs')/name
 if not (r/'results.json').exists():continue
 d=json.loads((r/'results.json').read_text())
 print(name)
 for family,v in d['families'].items():
  print(family,*[c['detail'].get('loss',c['detail'].get('residual',c['detail'].get('wall_sec',''))) if c['passed'] or 'loss' in c['detail'] else c['detail'] for c in d['cases'] if c['family']==family])
