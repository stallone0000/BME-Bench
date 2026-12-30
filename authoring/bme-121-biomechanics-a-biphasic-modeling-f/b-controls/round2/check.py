import json,sys,math
from pathlib import Path
cases=json.loads(Path(sys.argv[1]).read_text())
assert len(cases)==16
for i,(c,target,base,rho) in enumerate(cases):
    n=c['n']
    assert n%2==0 and 16<=n<=24
    assert .25<=c['a0']<=.4 and .08<=c['b0']-c['a0']<=.16
    assert len(c['readings'])==len(c['pressure'])==15
    assert all(len(y)==5 and y.count(None)<=1 and None not in y[:2] for y in c['readings'])
    assert sum(y.count(None) for y in c['readings'])==5
    assert min(c['pressure'])>0
    assert len(c['detector'])==8 and all(len(y)==2 for y in c['detector'])
    assert len(c['pulses'])==14 and len(c['protocol'])==16 and c['protocol'][0][0]==2.
    assert all(1.5<=p<=22 and 18<=d<=60 and 0<=g<=1 for p,d,g in c['pulses']+c['protocol'])
    assert len(target)==len(base)==6 and min(base)>1e-12
    assert list(map(len,target))==[15,16,16,16,16,16]
    for series,width in zip(target,[3,None,3,n-1,n,n]):
        if width:
            assert all(len(x)==width and all(map(math.isfinite,x)) for x in series)
        else:
            assert all(math.isfinite(x) and x>0 for x in series)
    assert all(all(x>y>0 for x,y in zip(p,p[1:])) for p in target[3])
    assert all(0<=x<=1 and 0<=y<=1 and z>=0 for x,y,z in target[2])
    assert all(a[0]<=b[0] and a[1]<=b[1] for a,b in zip(target[2],target[2][1:]))
print('16 valid records, minimum uncorrected errors',list(map(min,zip(*(row[2] for row in cases)))))
assert all(0<r[3]<2 for r in cases); print('rho',[round(r[3],4) for r in cases])
