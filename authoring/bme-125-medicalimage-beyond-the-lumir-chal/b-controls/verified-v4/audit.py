import numpy as np
import sys
sys.path.insert(0,'/tests')
from phantom import generate,pull
from metrics import score,jac,inner
from scipy import ndimage as nd
assert np.array_equal(nd.map_coordinates(np.arange(4),np.array([[-.1,.5,1.5,3,3.1]]),order=0,mode='constant'),[0,1,2,3,0])
for i in range(12):
    a,b,s,labels,truth=generate(i)
    x=np.indices(a.shape,dtype=float)
    assert 3<=min(s)<=max(s)<=6
    assert all(im.min()==0 and im.max()<=4 for im in (a,b))
    assert not b[pull(a,x+truth[1])==0].any()
    assert not np.any(score(i,np.asarray(truth),truth,labels,s))
    for d,(dest,src) in enumerate([(a,b),(b,a)]):
        f=truth[d]
        det=jac(x+f,True)
        baseline=np.mean((dest-src)**2)
        gain=np.mean((dest-pull(src,x+f))**2)/baseline
        rev=np.mean((dest-pull(src,x+truth[1-d]))**2)/baseline
        assert gain<1<rev
        assert np.allclose(det,np.linalg.det(np.array([np.gradient(c) for c in x+f]).transpose(2,3,4,0,1)[inner]))
        print(i,d,det.min(),det.max(),gain,rev,np.bincount(labels[d].ravel())[1:].min(),flush=True)
for sign in [-1,0]:
    try: jac(sign*x,True)
    except ValueError: continue
    raise AssertionError()
