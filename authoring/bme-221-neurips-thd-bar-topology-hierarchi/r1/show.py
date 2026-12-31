import json,sys
from pathlib import Path
for name in sys.argv[1:]:
 p=Path('r1',name,'results.json')
 if not p.is_file(): continue
 d=json.loads(p.read_text())
 print(name,d['counts'],d['elapsed_sec'])
 for x in d['cases']:
  if x['name'].startswith('R') and 'metrics' in x:
   print(x['name'],*[round(v,5) for v in x['metrics'].values()])
  elif not x['passed'] and not x['name'].startswith('pooled'): print(x['name'],x['detail'])
 print('pooled',*[round(x['metrics']['value'],5) for x in d['cases'] if x['name'].startswith('pooled') and 'value' in x['metrics']])
