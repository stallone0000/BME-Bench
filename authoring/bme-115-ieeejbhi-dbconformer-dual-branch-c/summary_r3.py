import json,sys
from pathlib import Path
for name in sys.argv[1:]:
 d=Path('results/r3')/name
 if not (d/'seconds').exists():continue
 j=json.loads((d/'results.json').read_text())
 print(name,j['counts'],(d/'seconds').read_text().strip())
 rows={}
 for c in j['cases']:
  if 'value' in c:rows.setdefault(c['family'],[]).append(c['value'])
  elif not c['pass']: print(c)
 for k,v in rows.items():print(f'{k:12}',*(f'{x*scale:.4f}' for x,scale in zip(v,[1000,1000,1000,1e6])))
