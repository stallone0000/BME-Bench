import json,sys
from pathlib import Path
limits=[.066,.043,.057,.0435,1.]
for p in sys.argv[1:]:
    a=json.load(open(p))['cases']
    vals=a[-1]['errors']+[max(c['risk'] for c in a[:-1])]
    print(p,sum(c['support'] for c in a[:-1]),max(c['theta_error'] for c in a[:-1]))
    print(' '.join('%7.5f'%v for v in vals))
    print(' '.join('%7.2f'%(100-100*v/t) for v,t in zip(vals,limits)))
