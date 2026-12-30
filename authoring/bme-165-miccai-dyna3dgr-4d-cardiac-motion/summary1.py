from pathlib import Path
import json,sys
for run in sys.argv[1:]:
 p=Path(__file__).parent/'runs/r1'/run/'results.json'
 if not p.exists(): continue
 r=json.loads(p.read_text())
 print(run,r['counts'],r.get("elapsed_sec"))
 for c in r['cases']:
  d=c.get("details",{})
  if c["family"]=="accuracy" and 'metrics' in d:
   print(c['name'],*[round(v,7) for v in d['metrics'].values()],*[round(v,1) for v in d['headroom_pct'].values()])
  elif not c['pass'] and c["family"]!="invariants":print(c['name'],str(d)[:400])
