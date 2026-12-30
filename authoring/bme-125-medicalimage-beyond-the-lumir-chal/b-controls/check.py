import sys
sys.path.insert(0,'/tests')
import numpy as np
from phantom import pair,sample
from metrics import jac,score,pull
x=np.indices((8,9,10),dtype=float)
assert jac(x)[1]==1
for flip in (0,-1):
    try: jac(x*np.array([flip,1,1])[:,None,None,None])
    except ValueError: pass
    else: raise AssertionError
l=np.arange(720).reshape(8,9,10)
p=x.copy()
p[2,0,0,:4]=[-1e-6,.5,8.5,9.01]
assert list(pull(l,p)[0,0,:4])==[0,1,9,0]
for i in range(12):
    images,s,m,r=pair(i)
    a,b=images
    x=np.indices(a.shape)
    mse=lambda u: np.mean((a-sample(b,x+u))**2)
    assert mse(r[0]) < mse(0) < mse(r[1])
    scores,det=score(i,r,r,m,s)
    assert (scores==0).all()
    print(i,mse(r[0]),mse(0),mse(r[1]),det)
