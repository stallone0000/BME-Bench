import json,sys
from pathlib import Path
for f in sys.argv[1:]:
 d=json.loads((Path(__file__).parent/'r1-evidence'/(f+'.json')).read_text())
 print(f,d.get('metrics'),d.get('detail'))
 for row in d['cases']:
  if 'stats' in row:
   s=row['stats']
   print(row['id'],*(round(v,6) for v in row['metrics'].values()),*(round(v,4) for v in [s['peak'],*s['full1'],*s['full2'],s['floor'],s['coverage']]),[e for e in row['errors'] if not e.startswith('pooled_')])
