import json,sys
from pathlib import Path
import numpy as np
for name in sys.argv[1:]:
 p=Path('repair')/name/'results.json'
 if not p.exists(): continue
 d=json.loads(p.read_text())
 print(name,d['counts'])
 if 'metrics' not in d.get('pooled',{}):print(d['cases'][0]); continue
 v=np.array([list(k['metrics'].values()) for k in d['cases']])
 print(v.round(5))
 print('mean', v.mean(0))
 print('limits',np.array([v.mean(0),*[v[idx].max(0) for idx in [[0,2,4,6],[1,3,7,8],[5,9,10,11]]]])*1.22)
