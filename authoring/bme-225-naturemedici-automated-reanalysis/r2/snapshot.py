from pathlib import Path
from statistics import mean
import json
r=Path(__file__).resolve().parent
rows=[]
for n in ['fresh1']+['replicate'+str(i) for i in range(1,8)]:
    f=r/(n+'.json')
    if not f.exists() or not f.stat().st_size:continue
    d=json.loads(f.read_text())
    loss={k+'-'+m:100*(1-v/d['ceilings'][k][m]) for k,row in d['metrics'].items() for m,v in row.items()}
    print(n,d['reward'],round(d['wall_s'],2),min(loss.values()),max(loss.values()))
    rows.append(loss)
av={m:mean(x[m] for x in rows) for m in rows[0]}
print('mean range',min(av.values()),max(av.values()))
print('outside', {k:round(v,2) for k,v in av.items() if v<15 or v>24})
