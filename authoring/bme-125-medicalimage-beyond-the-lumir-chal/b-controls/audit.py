from scores import *
from anatomy import pair
import numpy as np
from itertools import product
x=np.indices((9,10,11),dtype=float)
p=x+np.random.default_rng(3).normal(0,.08,x.shape)
j,m=jac(p)
dets=[]
for pt in product(range(1,8),range(1,9),range(1,10)):
    def D(v):return p[(slice(None),*tuple(pt+v))]-p[(slice(None),*pt)]
    a,b,c=np.eye(3,dtype=int)
    vol=lambda *v:np.linalg.det(np.stack(v))
    mid=vol(*[(D(e)-D(-e))/2 for e in (a,b,c)])
    assert np.isclose(mid,np.exp(j[tuple(np.array(pt)-1)]))
    dets.append(mid)
    for s in product([1,-1],repeat=3):
        dets.append(vol(*[k*D(k*e) for k,e in zip(s,(a,b,c))]))
    dets.extend([vol(D(-a-b),D(-a-c),D(-b-c)),vol(D(a+b),D(b+c),D(a+c))])
assert np.isclose(min(dets),m)
for bad in [-1,0]:
    p=x.copy()
    p[0]*=bad
    try:jac(p)
    except ValueError:pass
    else:raise AssertionError
p=x.copy()
p[0,1,1,1]=2.25
try:jac(p)
except ValueError:pass
else:raise AssertionError
src=np.arange(27).reshape(3,3,3)
assert labels(src,np.broadcast_to(np.array([[.5,-.01,2.01],[1,1,1],[1,1,1]]).reshape(3,1,1,3),(3,3,3,3)))[0,0].tolist()==[13,0,0]
for i in range(12):
    s,x,r,sc=pair(i)
    for k in range(2):
        a,l,points=sc[k]
        assert a.min()==0 and a.max()<=4 and len(np.unique(points))==512
        assert (np.bincount(l.flat[points])[1:]==32).all()
        v,low=direction(s,x,r[k],r[1-k],sc[k],sc[1-k],r[k],r[1-k])
        assert np.all(v==0) and low>0
        print(i,k,low)
