import json,sys
from pathlib import Path
for label in sys.argv[1:]:
 d=json.loads((Path(__file__).parent/'results/r1'/(label+'.json')).read_text())
 print(label,d['counts'],d.get('elapsed_sec'))
 for c in d['cases']:
  v=c['details']
  if 'metrics' in v: print(c['name'],*[v['metrics'][k] for k in ['W','H','L','T','R0','R48'] if k in v['metrics']])
  elif not c['passed'] or 'pack_192_sec' in v or 'gpu_limit_mib' in v: print(c['name'],str(v)[:330])
