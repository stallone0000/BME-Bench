import json
from pathlib import Path
root=Path(__file__).parent/'evidence/r1/pilot32'
def results(n):
    data=json.loads(next(s for s in (root/(n+'.log')).read_text().splitlines() if s.startswith('{')))
    return list(data['regimes'].values())
for n,seed in [('calibration',473291),('fresh',1910602078)]:
    matrix=[[.8*a+.2*b for a,b in zip(x,y)] for x,y in zip(results(n),results('extra-'+str(seed)))]
    print(seed)
    for v in zip(*matrix):
        print('pool,worst,min, guard bounds, slack cap', *(round(u,7) for u in [v[-1],max(v),min(v),max(v)/.85,max(v)/.76,min(v)/.72]))
