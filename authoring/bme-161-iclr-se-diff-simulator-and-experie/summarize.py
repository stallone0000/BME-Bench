import json,sys,statistics
from pathlib import Path
for name in sys.argv[1:]:
 p=Path('runs/r2')/name/'results.json'
 if not p.exists():continue
 d=json.loads(p.read_text())
 s=d['metrics']['subjects']
 print(name,d['counts'],d['resources']['elapsed_sec'])
 print([i['errors'] for i in s if i['errors']][:3])
 for r in sorted(set(j['regime'] for j in s)):
  a=[i['means'] for i in s if i['regime']==r and i['means']]
  if not a: continue
  print(r,len(a),' '.join('%s=%.5f (%.1f%%)'%(k,statistics.mean(m[k] for m in a),100*statistics.stdev(m[k] for m in a)/statistics.mean(m[k] for m in a)/len(a)**.5) for k in a[0]),'max V',sorted([(round(i['means']['Voltage'],2),i['index']) for i in s if i['regime']==r and i['means']])[-3:])
