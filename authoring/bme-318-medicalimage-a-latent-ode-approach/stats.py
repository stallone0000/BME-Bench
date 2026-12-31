import json,sys
from pathlib import Path
limits=[[.18,.369,.0258,.814,.214,9.3],[.221,.438,.0313,.98,.268,12.]]
def summary(p):
    data=json.loads(Path(p).read_text().splitlines()[0])
    print(p, len(data['invariant_failures']))
    for values,lim in zip((data['pooled'],list(map(max,zip(*data['regimes'])))),limits):
        print(' '.join('%.6g (%4.1f)'%(v,100*(1-v/l)) for v,l in zip(values,lim)))
    print([sum(v>l for v,l in zip(r,limits[1])) for r in data['regimes']])
for arg in sys.argv[1:]: summary(arg)
