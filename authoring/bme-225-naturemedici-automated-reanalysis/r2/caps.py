from pathlib import Path
import json
base=Path(__file__).resolve().parent
f=base.parents[2]/'tasks'/base.parent.name/'tests/exact_ref.py'
load=lambda trial:json.loads((base/(trial+'.json')).read_text())['metrics']
dev,cal=load('devcal'),load('calibration')
lines=['CEILINGS = {']
for k,row in dev.items():
    line=[]
    for name,x in row.items():
        y=(cal[k][name]+load('initial/fresh1')[k][name])/2
        limit=round((.33*x+.67*y)/.805,6)
        if k=='C': x=load('initial/fresh1')[k][name]
        limit=max(round(x/.848,6),min(round(x/.762,6),limit))
        print(k,name,x,y,limit,round(100*(1-x/limit),2),round(100*(1-y/limit),2))
        line.append(f'{name}={limit:.6f}')
    lines.append(f"    '{k}': dict("+', '.join(line)+'),')
lines.append('}')
s=f.read_text()
f.write_text(s[:s.index('CEILINGS =')]+'\n'.join(lines)+s[s.index('\n}',s.index('CEILINGS ='))+2:])
