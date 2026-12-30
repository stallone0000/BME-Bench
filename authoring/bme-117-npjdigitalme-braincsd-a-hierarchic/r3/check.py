import json,sys
from pathlib import Path
for f in sorted((Path(__file__).parent/'final').glob('*/results.json')):
 d=json.loads(f.read_text())
 if 'seconds' not in d:continue
 v=[(100-100*c['value']/c['limit'],c['family'],c['name']) for c in d['cases'] if 'value' in c]
 print(f.parent.name,d['counts'],d['seconds'],d['peak_bytes'])
 if v:
  print(min(v),max(v))
  if d['counts']['fail']==0:print([i for i in v if not 15<=i[0]<=24])
