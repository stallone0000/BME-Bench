"""Check the private ground truth and the implementation of the orientation invariant."""
import sys
sys.path.insert(0, '/tests')
import numpy as np
from phantom import pair, CASES
from metrics import score
from digital import calc_jac_dets, calc_measurements
from itertools import product

def explicit(p):
    c=p[:,1:-1,1:-1,1:-1]
    def diff(h):
        return p[(slice(None),)+tuple(slice(1+i,n-1+i) for i,n in zip(h,p.shape[1:]))]-c
    def det(*columns):
        return np.linalg.det(np.moveaxis(np.stack(columns),[0,1],[-1,-2]))
    out={}
    for signs in product([1,-1],repeat=3):
        key=''.join(('+' if s==1 else '-')+k for s,k in zip(signs,'xyz'))
        out[key]=det(*(s*diff(s*e) for s,e in zip(signs,np.eye(3,dtype=int))))
    out['Jstar_1']=det(diff((-1,-1,0)),diff((-1,0,-1)),diff((0,-1,-1)))
    out['Jstar_2']=det(diff((1,1,0)),diff((0,1,1)),diff((1,0,1)))
    return out

p=np.indices((7,8,9))+np.random.default_rng(11).normal(0,.5,(3,7,8,9))
j=calc_jac_dets(p)
for key,d in explicit(p).items():
    np.testing.assert_allclose(j[key],d,atol=1e-10)
assert calc_measurements(j,1.)[2]>0
print('Ten tetrahedra and negative volume detection verified.')
for i in range(len(CASES)):
    data,truth=pair(i)
    f,m,s=data
    assert 3<=min(s)<=max(s)<=6
    assert all(t.min()==0 and t.max()<=4 for t in (f,m))
    assert all(np.bincount(t.ravel())[1:].min()>=32 for t in truth[:2])
    row,safe=score(data,truth,truth[2:])
    assert safe and max(row)<1e-10
    print(i,'truth',row.round(7))
