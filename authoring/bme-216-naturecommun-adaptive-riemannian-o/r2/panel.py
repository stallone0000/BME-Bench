from compare import *
from statistics import mean
here=Path(__file__).resolve().parent
ds=[data(n) for n in sys.argv[1:]]
r=json.loads((here/'oracle4/results.json').read_text())
caps={c['name'][4:]:c['limit'] for c in r['cases'] if 'value' in c}
m={k:100*(1-mean([d[k] for d in ds])/v) for k,v in caps.items()}
show(m,2)
for k,v in caps.items():
    s=[d[k] for d in ds]
    if max(s)/min(s)>.85/.76:print(k,'range',min(s),max(s))
