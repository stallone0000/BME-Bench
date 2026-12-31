from pathlib import Path
import json,sys,math
a=Path(__file__).resolve().parent
def get(label):
 s=json.loads((a/'results/r2'/f'{label}.json').read_text())['metrics_summary']
 return [list(m.values()) for m in s.values()]
records=[get(k) for k in sys.argv[1:]]
out=[]
for i,group in enumerate(zip(*records)):
 row=[]
 for col in zip(*group):
    high,low=max(col),min(col)
    target=.815 if not i else .80
    v=round(min(low/.761, max(high/.849,(high+low)/2/target)),5)
    row.append(v)
    print(f'{v:.5f} ({100*(1-high/v):4.1f}-{100*(1-low/v):4.1f})',end=' ')
 print()
 out.append(row)
(a/'limits-r2.json').write_text(json.dumps(out))
