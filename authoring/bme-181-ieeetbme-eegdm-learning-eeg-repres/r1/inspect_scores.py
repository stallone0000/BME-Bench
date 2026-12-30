import json,sys
from pathlib import Path
import math
for case in sys.argv[1:]:
 p=Path(__file__).parent/'results/r1'/(case+'.json')
 if not p.exists():continue
 d=json.loads(p.read_text())
 print(case,d['counts'])
 print('failed',[(x['id'],x['detail']) for x in d['cases'] if not x['pass'] and x['family'][:3] not in ['F05','F06']][:5])
 for r,v in d['regime_means'].items(): print(r[:3],*[round(x,4) for x in v.values()])
 for what in ['pooled','max_regime']:print(what,*[round(m[what],4) for m in d['metrics'].values()])
