"""Direct checks of independently graded hard gates."""
import sys
from pathlib import Path
import numpy as np
a = Path(__file__).resolve().parent
sys.path[:0] = [str(a.parents[1]/'tasks'/a.name/'tests')]
from measure import score,reference
from phantom import cases,BITS
_,c=next(cases(83,1))
p,m=reference(c)
assert np.allclose(p.sum((1,2)),1)
assert np.all(m[:,255]==0)
# Boundary cases use diagonal target response, independent of the planner.
c.update(target=np.tile(np.eye(8).repeat(3,axis=0),(3,1,1)),
         organ=np.zeros((3,3,12,8)),cord=np.zeros((3,4,8)),bath=np.ones(8))
w=np.ones(8)
def reject(reason,case=c,post=p,miss=m,f=255,weight=w):
    try:
        score(case,post,miss,f,weight)
    except ValueError as exc:
        assert str(exc)==reason,(str(exc),reason)
        print('rejected',reason)
    else:
        raise AssertionError(reason)
score(c,p,m,255,w)
reject('posterior',post=p[:,::-1])
reject('posterior',miss=m[:,::-1])
reject('weight',weight=w*1.51)
reject('coverage',weight=w*.999998)
reject('hot',weight=w*1.320002)
for key,val in [('cord',.65),('organ',.95)]:
    x=c[key].copy()
    x[-1,...,0]=val
    score(dict(c,**{key:x}),p,m,255,w)
    x[-1,...,0]+=2e-6
    reject(key,case=dict(c,**{key:x}))
f=254
tau=np.quantile(m[:,f],.975)
reject('credible miss',case=dict(c,tau=tau),f=f)
score(dict(c,tau=np.nextafter(tau,1.)),p,m,f,w)
c['scans'][0,-1]=1
p,m=reference(c)
reject('positive',case=c,post=p,miss=m,f=f)
print('boundary checks passed')
