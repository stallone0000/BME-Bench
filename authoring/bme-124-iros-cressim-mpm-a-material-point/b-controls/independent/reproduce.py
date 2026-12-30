"""Recompute the limiting replay from the independent solver and captured fits."""
import json,math,subprocess
d=json.load(open('generated/6.json'))
start=2+84*int(d['replay'].split()[2])
def field(y):
    return [x-int(k%12 in (3,7,11)) for k,x in enumerate(y[start:]) if k%12>=3]
truth=field(d['target'])
for name in ('oracle','symmetric','archived','strong'):
    rows=json.load(open(name+'.json'))['cases']
    p=next(c['estimate'] for c in rows if c['family']=='fit_replay' and c['name']==6)
    y=subprocess.check_output(['ref/bench'],input=(d['replay']+' '.join(map(str,p))+'\n').encode())
    pred=field(list(map(float,y.split())))
    assert len(pred)==len(truth)==6480
    rel=math.sqrt(math.fsum((a-b)**2 for a,b in zip(pred,truth))/math.fsum(b*b for b in truth))
    print(name,rel,100*(1-rel/.01375))
