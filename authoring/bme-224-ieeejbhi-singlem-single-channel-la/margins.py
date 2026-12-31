from pathlib import Path
import sys, json
for k in sys.argv[1:]:
 p=Path(__file__).parent/'results/r1'/(k+'.json')
 if not p.exists():continue
 d=json.loads(p.read_text())
 print(k,d['counts'],d['elapsed_sec'])
 for c in d['cases']:
  v=c['details']
  if 'headroom_pct' in v:
   print(c['name'],*[f"{a}={b}" for a,b in v['headroom_pct'].items() if not 15<=b<=24])
  elif not c['passed']:print(c)
