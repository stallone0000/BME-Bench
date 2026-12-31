import json,ast
from pathlib import Path
root=Path('r2-results')
data={k:list(json.loads((root/dir/'results.json').read_text())['metrics'].values())[:4] for k,dir in [('173853389','first-freeze/dev'),('152558747698720','first-freeze/fresh'),('341871','cross')]}
for l in (root/'clocks.log').read_text().splitlines():
    k,i,*_=l.split()
    row=data[k][int(i)]
    delta=ast.literal_eval(l[l.rindex('['):])
    for name,change in zip(row,delta): row[name]+=change
for reg in range(5):
    x=[]
    for k in data:
        rows=[list(r.values()) for r in data[k]]
        x.append(rows[reg] if reg<4 else [sum(vals)/4 for vals in zip(*rows)])
    print(reg)
    for row in x:print(*[round(v,7) for v in row])
    print('target', [round(sum(v)/3/(.82 if reg==4 else .802),6) for v in zip(*x)])
