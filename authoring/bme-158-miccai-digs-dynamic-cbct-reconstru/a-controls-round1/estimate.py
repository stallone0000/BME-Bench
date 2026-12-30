from pathlib import Path
import re
from statistics import mean
import json
here=Path(__file__).resolve().parent
limits=json.loads((here/'limits.json').read_text())
def parse(fo):
    rows={}
    for r in (here/fo/'console.log').read_text().splitlines():
        if 'rmse=' not in r:continue
        v,s,p,e,l,t,j=[float(x) for x in re.findall(r'\b(?:rmse|dssim|proj|epe|live|tre|jmae)=([\d.]+)',r)]
        rows[r.split()[1][:3]]=[v,s,p,.85*e+.15*t,l,j]
    return rows
for label,old in [('multiview','dev'),('multiview-stress','unseen')]:
    vals=parse('oracle/'+label)
    print(label,len(vals))
    est={k:[x*y for x,y in zip(v,(.92,.83,.884,.86,1.,.85))] for k,v in parse('oracle/'+old).items()}
    if old=='dev': est.update({k:v for k,v in parse('pilot/triple').items() if k in ('R10','R12')})
    est.update(vals)
    for k,line in zip(limits,zip(*est.values())):
        a,b=limits[k]
        print('%25s %0.5f %5.1f%% %0.5f %5.1f%%'%(k,mean(line),100*(1-mean(line)/a),max(line),100*(1-max(line)/b)))
