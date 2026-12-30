import json,sys
from pathlib import Path
from statistics import mean
vs=[]
for f in sys.argv[1:]:
 v=[x['epochs'] for x in json.load(open(f))['cases'] if 'epochs' in x]
 vs.append([[[(mean(y)+max(y))/2 for y in zip(*z)] for z in v[j:j+6]] for j in range(0,36,6)])
for method in [lambda a:mean([max(a),mean(a)]),lambda a:mean(sorted(a)[-2:]),lambda a:mean(sorted(a)[-3:]),lambda a:mean(sorted(a)[-4:]),lambda a:mean(a),lambda a:(mean(x**3 for x in a))**(1/3)]:
 s=[[max(method([r[j] for r in g]) for g in v) for j in range(6)] for v in vs]
 print([[round(x,5) for x in [min(z),max(z),max(z)/.85,min(z)/.76,max(z)/min(z)]] for z in zip(*s)])
