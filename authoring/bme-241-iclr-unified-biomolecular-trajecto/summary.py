import json,sys
from pathlib import Path
for label in sys.argv[1:]:
 d=json.loads((Path(__file__).parent/'evidence/r1'/label/'results.json').read_text())
 print(label,d['reward'],d['counts'],d['elapsed_sec'])
 for k,v in list(d.get('regime_means',{}).items())+[('pooled',d.get('pooled',{}))]:
  print(k,*[round(x,6) for x in v.values()])
 for c in [c for c in d['cases'] if not c['pass'] and 'metrics' not in c][:3]: print(c)
