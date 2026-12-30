import sys,json
from pathlib import Path
for arg in sys.argv[1:]:
 f=Path(arg)/'results.json'
 if not f.exists():continue
 d=json.loads(f.read_text())
 print(arg,d['counts'],d.get('runtime_sec'),d.get('max_rss_mib'),d.get('prediction_sha256'))
 for r,v in d['families'].items():
  if 'means' in v: print(r,v['pass'], *v['headroom_pct'].values())
 print(d["cases"][12:18])
