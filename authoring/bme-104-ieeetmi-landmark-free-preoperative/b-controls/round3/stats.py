from pathlib import Path
import json
for path in sorted(Path('.').glob('*.json')):
 if path.stem=='strong-A': continue
 if not path.stat().st_size:continue
 j=json.loads(path.read_text())
 print(path,j['counts'],j.get('worker_seconds'),j.get('peak_bytes'))
 for n in (120,12,6):
  a=[c for c in j['cases'] if c['name'].startswith(str(n)+' frames')]
  if a:
   print(n,[round(max(x['value'] for x in a[k::6]),6) for k in range(6)])
 print([x for x in j['cases'] if not x['pass']][:1])
