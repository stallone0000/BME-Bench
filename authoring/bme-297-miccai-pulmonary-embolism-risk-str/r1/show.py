import json,sys
from pathlib import Path
for name in sys.argv[1:]:
 data=json.loads((Path('logs')/name/'results.json').read_text())
 print(name,data['counts'],data['elapsed_sec'])
 for k in ['G01','G02','G03','G04','pooled']:
  print(k,*['%.6f'%c['value'] for c in data['cases'] if c['name'].startswith(k+'_') and 'value' in c])
 for c in data['cases']:
  if not c['passed'] and 'value' not in c:print(c);break
