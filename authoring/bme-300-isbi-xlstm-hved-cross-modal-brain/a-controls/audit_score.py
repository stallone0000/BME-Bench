import sys
sys.path.insert(0,'/tests')
from grade import score
from phantom import make, N
import numpy as np
from itertools import product
for i in range(15):
    exam,t,y=make(50246,i,33)
    seen=exam['present']
    assert (exam['scan'][~seen]==0).all()
    assert np.allclose(score(t,y,t,y,seen)[0],0)
    # Inject both kinds of image error, and labels on a positive boundary.
    p=np.roll(t,2,axis=2)
    pred=y.copy()
    pred[0]+=0.01
    pred[1,:10]+=.06
    pred[2,:,12:16]-=.04
    pred[3,:,:,::3]+=.05
    t[-1,-1,-1]=4
    t[-1,-2,-1]=3
    err,fp=score(p,pred,t,y,seen)
    expected=[]
    for codes in ([1,2,3],[1,3],[3]):
        m=np.isin(t,codes)
        n=np.isin(p,codes)
        expected.append(1-2*(m&n).sum()/(m.sum()+n.sum()))
    residual=pred-y
    channels=np.flatnonzero(~seen) if not seen.all() else range(4)
    voxels=list(zip(*np.where(t!=0)))
    expected.append(np.sqrt(np.mean([residual[(c,*v)]**2 for c,v in product(channels,voxels)])))
    edges=[]
    for v in voxels:
        for d in range(3):
            u=list(v)
            u[d]+=1
            if u[d]<N:
                edges.extend((residual[(slice(None),*u)]-residual[(slice(None),*v)])**2)
    expected.append(np.sqrt(np.mean(edges)))
    np.testing.assert_allclose(err,expected,atol=1.e-12,rtol=0)
    assert np.isclose(fp,np.isin(p[t==0],[1,2,3]).mean())
print('Independent voxel/edge enumeration passed all 15 masks.')
