import itertools,sys
sys.path.insert(0,'/tests')
import numpy as np
from metrics import jac
rng=np.random.default_rng(407)
x=np.indices((8,9,10),dtype=float)
y=x+rng.normal(0,.07,x.shape)
logj,low=jac(y)
minimum=1
for idx in np.ndindex(logj.shape):
    center=np.array(idx)+1
    d=lambda v:y[(slice(None),*tuple(center+v))]-y[(slice(None),*center)]
    det=lambda cols:np.linalg.det(np.stack(cols,axis=1))
    axes=np.eye(3,dtype=int)
    j=det([(d(e)-d(-e))/2 for e in axes])
    np.testing.assert_allclose(np.log(j),logj[idx],atol=1e-14)
    minimum=min(minimum,j)
    for signs in itertools.product([-1,1],repeat=3):
        minimum=min(minimum,det([s*d(s*e) for s,e in zip(signs,axes)]))
    a,b,c=axes
    minimum=min(minimum,det([d(-a-b),d(-a-c),d(-b-c)]),det([d(a+b),d(b+c),d(a+c)]))
np.testing.assert_allclose(minimum,low,atol=1e-14)
print(minimum,low)
