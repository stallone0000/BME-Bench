import json
from pathlib import Path
exec(open('check.py').read().split('for label in')[0])
for f,l in [('cal1','compound_dev'),('calibration4/fresh1','compound_pilot')]:
 if not Path(l+'.json').exists():continue
 d=json.load(open(f+'.json'))
 k='compound_shift_overlap'
 scores=d['regimes'][k]
 for m,x in json.load(open(l+'.json'))['regimes'][k].items():
    scores[m]=.5*(scores[m]+x)
    a=[r[m] for r in d['regimes'].values()]
    d['pooled'][m]=sum(a)/6
    d['max_regime'][m]=max(a)
 for scope,lim in locks.items():
    print(f, scope, [(m,round(d[scope][m],5),round((1-d[scope][m]/v)*100,3)) for m,v in lim.items()])
